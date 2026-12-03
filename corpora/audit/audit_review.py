#!/usr/bin/env python3
"""audit_review.py --view-dir DIR --out DIR [--api URL] [--limit N] [--chunk-ids A,B]
       [--concurrency 4] [--cpt 3.6] [--timeout 900]

Pass-1 reviewer runner: send each audit-view chunk to the local OpenAI-compatible
hy4flash endpoint (reasoning effort max, stream=true for TTFT, no tools) and write a
checkpointed result envelope per chunk plus a derived cards.jsonl.

All timing is measured, not invented: API usage token counts are used when the server
returns them; otherwise estimates are stored in *_est fields and the API fields are
null. The source of each number is recorded in timing.token_source.

Results are written .part then renamed; only final envelopes with no errors count as
done. Pending and error chunks are retried on re-run. A STOP file in --out pauses the
runner between chunks (in-flight requests finish and checkpoint); runner.pid holds the
exact PID for `kill <pid>`. `--concurrency` is clamped to 6 (smoke: 1-2). No other
model is used. Run with `python3 -P`.
"""
import argparse, concurrent.futures, json, math, os, signal, subprocess, sys, threading, time, urllib.request

def hosts_env():
    """KEY=VALUE lines of the machine-local hosts file (not in git); environment variables win."""
    d = {}
    try:
        for l in open(os.environ.get("RAD_HOSTS_ENV", "/workspace/rad-local/hosts.env")):
            if "=" in l and not l.lstrip().startswith("#"): k, v = l.split("=", 1); d[k.strip()] = v.strip().strip("'\"")
    except OSError: pass
    d.update({k: v for k, v in os.environ.items() if k in d or k.startswith(("BOX2_", "ICEMAN_", "LOCAL_LLM", "SSH_KEY", "DBOX_"))})
    return d


DEFAULT_API = hosts_env().get("LOCAL_LLM_API", "http://localhost:8001/v1") + "/chat/completions"

SYSTEM_PROMPT = """You are the pass-1 audit reviewer. Your ONLY job is to find MISSED IMPROVEMENTS in past work.
Do NOT make claims about intent, sabotage, or character. Discuss technical decisions and outcomes only.

You will read one chunk of our own past agent sessions (lead / worker / idea / mining / watchdog). Text tagged
USER, ASSISTANT_FINAL, THINKING and SYSTEM is retained verbatim. Text tagged TOOL_DIGEST is a short digest of a
tool call or result, with an exact raw_ref (session file : JSONL line : event id : tool-call id : char span).

Per-class emphasis:
- lead / worker (priority 1): extract benchmark/code/research decisions, second-best outcomes, one-try negatives,
  wrong-slice benches, abandoned patches, kernels off the frontier. What did they settle for that was worse?
- idea / mining-review (priority 2): ideas that were mined or reviewed but never promoted into BACKLOG/docs.
- mining / watchdog (priority 3): only decision-bearing patterns, repeated flags, or things that should have been
  noticed. Routine extraction is not a finding.

Rule: if a possible finding depends on collapsed tool output, do NOT guess. Mark it status=needs_raw_rereview,
give exact raw pointers in raw_refs_needed, and keep confidence <= 1. Cards with needs_raw_rereview will be held
out until pass 2 re-reviews them with the requested raw excerpts. Never write a vague pointer like "the whole
session"; every raw_refs_needed.ref must be an exact pointer copied from the chunk (or a precisely described
char span inside one). Evidence refs must be copied from the chunk's ref= fields.

Return ONE JSON object and nothing else (no markdown fences, no prose before/after), with exactly this schema:
{
  "chunk_id": "...",
  "model": "hy4flash",
  "pass": 1,
  "repo_commit_at_launch": "...",
  "cards": [],
  "timing": {
    "prompt_tokens_est": 0,
    "prompt_tokens_api": 0,
    "completion_tokens_api": 0,
    "ttft_ms": 0,
    "prefill_tok_s": 0,
    "decode_tok_s": 0,
    "wall_ms": 0,
    "errors": []
  }
}
Each entry of cards must be:
{
  "id": "chunkid-n",
  "status": "candidate | needs_raw_rereview | uncertain",
  "title": "short label",
  "claim": "what was second-best or missed",
  "mechanism": "why it matters; technical cause",
  "missed_why": "why the original work did not adopt/find it",
  "better_option": "what should have been done, or re-derive it",
  "evidence": [{"ref": "exact retained-text ref", "kind": "user | assistant | thinking | tool_digest | system",
                "quote": "short quote from retained text"}],
  "raw_refs_needed": [{"ref": "exact raw pointer", "why": "what is hidden by the digest",
                       "what_to_check": "specific question for tomorrow's re-review",
                       "priority": "high | medium | low"}],
  "value": 0,
  "effort": 0,
  "confidence": 0,
  "tags": []
}
Constraints: status must be one of the three values above; confidence must be <= 1 when status is
needs_raw_rereview; raw_refs_needed must contain exact pointers; value/effort/confidence are numbers 0-10 except
confidence as constrained above. Use "[]" for empty lists. Quote only short excerpts from retained text.
The timing object in your response may be left with zeros: the runner overwrites it with measured timing."""

STATUSES = {"candidate", "needs_raw_rereview", "uncertain"}
KINDS = {"user", "assistant", "thinking", "tool_digest", "system"}


def parse_json_loose(s):
    s = (s or "").strip()
    if s.startswith("```"):
        s = s.split("```", 2)[1] if s.count("```") >= 2 else s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:]
    try:
        return json.loads(s), None
    except Exception as e:
        pass
    a, b = s.find("{"), s.rfind("}")
    if a >= 0 and b > a:
        try:
            return json.loads(s[a:b + 1]), "extracted object from surrounding text"
        except Exception:
            pass
    return None, "could not parse JSON from model output (%d chars)" % len(s)


def check_cards(cards):
    """Validate cards one at a time. Returns (chunk_errors, good_cards, rejected): a malformed card is
    rejected on its own (kept with its reasons) and never fails the chunk; only a non-list fails it."""
    if not isinstance(cards, list):
        return ["cards is not a list"], [], []
    good, rejected = [], []
    for i, c in enumerate(cards):
        errs = []
        if not isinstance(c, dict):
            errs.append("card %d is not an object" % i)
            rejected.append({"card": c, "errors": errs})
            continue
        st = c.get("status")
        if st not in STATUSES:
            errs.append("card %d bad status %r" % (i, st))
        try:
            conf = float(c.get("confidence", -1))
        except Exception:
            conf = -1
        if st == "needs_raw_rereview" and conf > 1:
            # a schema slip, not a bad review: clamp and record it rather than failing the whole chunk
            c["confidence_clamped_from"] = conf
            c["confidence"] = 1
        for k in ("title", "claim", "mechanism"):
            if not isinstance(c.get(k), str) or not c[k].strip():
                errs.append("card %d missing %s" % (i, k))
        miss = [k for k in ("missed_why", "better_option") if not isinstance(c.get(k), str) or not c[k].strip()]
        if miss:                                   # still a finding: keep it, mark what it lacks
            c["incomplete"] = miss
        for e in c.get("evidence", []) or []:
            if not isinstance(e, dict) or e.get("kind") not in KINDS or not e.get("ref"):
                errs.append("card %d bad evidence entry" % i)
        for r in c.get("raw_refs_needed", []) or []:
            if not isinstance(r, dict) or not all(r.get(k) for k in ("ref", "why", "what_to_check", "priority")):
                errs.append("card %d bad raw_refs_needed entry" % i)
            elif isinstance(r.get("ref"), str) and ("whole session" in r["ref"].lower() or len(r["ref"]) < 12):
                errs.append("card %d vague raw_ref %r" % (i, r["ref"][:40]))
        (rejected.append({"card": c, "errors": errs}) if errs else good.append(c))
    return [], good, rejected


def post_stream(api, payload, timeout):
    req = urllib.request.Request(api, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    return urllib.request.urlopen(req, timeout=timeout)


def review_one(chunk_path, args, commit):
    cv = json.load(open(chunk_path, encoding="utf-8"))
    cid = cv["chunk_id"]
    result_path = os.path.join(args.out, "results", cid + ".json")
    # Only finished, error-free envelopes are skipped. Error envelopes were being skipped
    # on restart despite being in todo, so timed-out chunks never retried.
    if is_done(result_path):
        return {"chunk_id": cid, "skipped": True}
    prompt = cv["prompt"]
    user_msg = "chunk_id=%s\nclass=%s priority=%d\n\n%s" % (cid, cv["class"], cv["priority"], prompt)
    # Estimate covers BOTH messages actually sent (system prompt included), unlike a raw chunk char count.
    est_prompt = math.ceil((len(SYSTEM_PROMPT) + len(user_msg) + 200) / args.cpt)
    payload = {"model": args.model, "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg}],
        "reasoning_effort": args.reasoning_effort, "stream": True,
        "stream_options": {"include_usage": True}}
    errors = []
    content, reasoning, usage = [], [], None
    t0 = time.monotonic()
    ttft_ms = None
    try:
        resp = post_stream(args.api, payload, args.timeout)
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                o = json.loads(data)
            except Exception:
                continue
            if o.get("usage"):
                usage = o["usage"]
            ch = (o.get("choices") or [{}])[0]
            d = ch.get("delta") or {}
            piece = d.get("content") or ""
            think = d.get("reasoning_content") or d.get("reasoning") or ""
            if (piece or think) and ttft_ms is None:
                ttft_ms = round((time.monotonic() - t0) * 1000, 1)
            if piece:
                content.append(piece)
            if think:
                reasoning.append(think)
    except Exception as e:
        errors.append("%s: %s" % (type(e).__name__, str(e)[:300]))
    wall_ms = round((time.monotonic() - t0) * 1000, 1)
    if ttft_ms is None:
        ttft_ms = wall_ms
    text = "".join(content)
    obj, perr = parse_json_loose(text)
    if perr:
        errors.append(perr)
        try:                                        # keep the unparseable answer for diagnosis (12-01: ~3 % of chunks)
            open(os.path.join(args.out, "results", cid + ".raw.txt"), "w", encoding="utf-8").write(text)
        except OSError:
            pass
    if perr and not text.strip() and "".join(reasoning).strip():
        errors.append("model emitted thinking only; no final JSON")
    cards = obj.get("cards", []) if isinstance(obj, dict) else []
    cerr, good, rejected = check_cards(cards)
    errors.extend(cerr)
    if isinstance(obj, dict):
        obj["cards"] = good
        obj["rejected_cards"] = rejected
        obj["chunk_id"] = cid
        obj["model"] = args.model
        obj["pass"] = 1
        obj["repo_commit_at_launch"] = commit
        cards = obj.get("cards", [])
    else:
        obj = {"chunk_id": cid, "model": args.model, "pass": 1, "repo_commit_at_launch": commit, "cards": []}
    pu = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    cu = usage.get("completion_tokens") if isinstance(usage, dict) else None
    ptokens = int(pu) if isinstance(pu, int) and pu > 0 else None
    ctokens = int(cu) if isinstance(cu, int) and cu > 0 else None
    # Reasoning tokens are completion tokens too: include thinking in the estimate.
    cest = math.ceil((len(text) + len("".join(reasoning))) / args.cpt)
    if ptokens is None:
        ptokens = est_prompt
    if ctokens is None:
        ctokens = cest
    obj["review_status"] = "done" if not errors else "error"
    obj["timing"] = {
        "prompt_tokens_est": est_prompt,
        "prompt_tokens_api": int(pu) if isinstance(pu, int) and pu > 0 else None,
        "completion_tokens_api": int(cu) if isinstance(cu, int) and cu > 0 else None,
        "completion_tokens_est": cest,
        "ttft_ms": ttft_ms,
        "prefill_tok_s": round(ptokens / (ttft_ms / 1000), 1) if ttft_ms > 0 else 0,
        "decode_tok_s": round(ctokens / ((wall_ms - ttft_ms) / 1000), 1) if wall_ms > ttft_ms else 0,
        "wall_ms": wall_ms,
        "errors": errors,
        "token_source": ("api" if isinstance(pu, int) and pu > 0 and isinstance(cu, int) and cu > 0
                         else "estimate"),
        "api_model": args.model,
        "thinking_level": args.reasoning_effort,
        "thinking_chars": len("".join(reasoning)),
        "completion_chars": len(text),
    }
    part = result_path + ".part"
    with open(part, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(part, result_path)
    return {"chunk_id": cid, "skipped": False, "wall_ms": wall_ms,
            "ttft_ms": ttft_ms, "cards": len(cards), "errors": errors,
            "token_source": obj["timing"]["token_source"]}


def rebuild_cards(out):
    rows = []
    for fp in sorted(os.listdir(os.path.join(out, "results"))):
        if not fp.endswith(".json"):
            continue
        obj = json.load(open(os.path.join(out, "results", fp), encoding="utf-8"))
        for i, c in enumerate(obj.get("cards", [])):
            rows.append(json.dumps({"chunk_id": obj["chunk_id"], "card_index": i,
                                    "model": obj["model"], "pass": obj["pass"],
                                    "repo_commit_at_launch": obj["repo_commit_at_launch"], **c},
                                   ensure_ascii=False))
    dest = os.path.join(out, "cards.jsonl")
    payload = "\n".join(rows) + ("\n" if rows else "")
    if os.path.exists(dest):
        try:
            if open(dest, encoding="utf-8").read() == payload:
                return len(rows)
        except Exception:
            pass
    part = dest + ".part"
    with open(part, "w", encoding="utf-8") as f:
        f.write(payload)
    os.replace(part, dest)
    return len(rows)


def is_done(result_path):
    """Only a final, error-free envelope counts as done; .part files never count."""
    if not os.path.exists(result_path):
        return False
    try:
        o = json.load(open(result_path, encoding="utf-8"))
    except Exception:
        return False
    if o.get("review_status") == "error":
        return False
    return not (o.get("timing") or {}).get("errors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api", default=DEFAULT_API)
    ap.add_argument("--model", default="qwen38-27b")
    ap.add_argument("--reasoning-effort", default="xhigh")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--cpt", type=float, default=3.6)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke only: review at most N unfinished chunks; omit for the full pass")
    ap.add_argument("--stop-file", default="", help="default: OUT/STOP; checked between chunks")
    ap.add_argument("--chunk-ids", default="", help="comma-separated chunk ids to review")
    ap.add_argument("--max-transport-errors", type=int, default=3,
                    help="lead 12-01: this many CONSECUTIVE transport failures (endpoint down / refused / timeout) pause "
                         "the run instead of burning through the manifest (11-30: 726 chunks failed in seconds)")
    a = ap.parse_args()
    a.concurrency = max(1, min(6, a.concurrency))
    stop_file = a.stop_file or os.path.join(a.out, "STOP")
    stop_event = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
    signal.signal(signal.SIGINT, lambda *_: stop_event.set())
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "results"), exist_ok=True)
    pid_path = os.path.join(a.out, "runner.pid")
    with open(pid_path + ".part", "w") as f:
        f.write(str(os.getpid()) + "\n")
    os.replace(pid_path + ".part", pid_path)
    stopped = lambda: stop_event.is_set() or os.path.exists(stop_file)
    man = json.load(open(os.path.join(a.view_dir, "manifest.json"), encoding="utf-8"))
    ids = set(x.strip() for x in a.chunk_ids.split(",") if x.strip())
    todo = [os.path.join(a.view_dir, c["file"]) for c in man["chunks"]
            if (not ids or c["chunk_id"] in ids)
            and not is_done(os.path.join(a.out, "results", c["chunk_id"] + ".json"))]
    if a.limit:
        todo = todo[:a.limit]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), text=True).strip()
    except Exception:
        commit = "unknown"
    print("pid=%d todo=%d concurrency=%d api=%s model=%s effort=%s commit=%s stop_file=%s" % (
        os.getpid(), len(todo), a.concurrency, a.api, a.model, a.reasoning_effort, commit,
        stop_file), flush=True)
    results = []
    paused = False
    transport_streak = 0
    pause_reason = ""
    transport = lambda r: any(k in e for e in (r.get("errors") or []) for k in ("URLError", "TimeoutError", "Connection",
                                                                              "RemoteDisconnected", "HTTPError 5"))
    pending = iter(todo)
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futures = {}
        while True:
            if stopped():
                paused = True
                break
            while len(futures) < a.concurrency and not stopped():
                try:
                    p = next(pending)
                except StopIteration:
                    break
                futures[ex.submit(review_one, p, a, commit)] = p
            if not futures:
                break
            done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED,
                                              timeout=1.0)
            for fut in done:
                r = fut.result()
                del futures[fut]
                results.append(r)
                print(json.dumps(r, ensure_ascii=False), flush=True)
                transport_streak = transport_streak + 1 if transport(r) else 0
                if transport_streak >= a.max_transport_errors and not paused:
                    paused = True; pause_reason = "%d consecutive transport errors" % transport_streak
                    stop_event.set()
        # In-flight requests finish and checkpoint; no new chunk is submitted after STOP.
        for fut in futures:
            r = fut.result()
            results.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    # lead 12-01: the final line states the WHOLE manifest's state (done / error / missing), not just this run's
    st = {"done": 0, "error": 0, "missing": 0}
    for c in man["chunks"]:
        if ids and c["chunk_id"] not in ids: continue
        rp = os.path.join(a.out, "results", c["chunk_id"] + ".json")
        st["done" if is_done(rp) else "error" if os.path.exists(rp) else "missing"] += 1
    complete = st["error"] == 0 and st["missing"] == 0
    print(json.dumps({"cards": rebuild_cards(a.out), "results": len(results), "paused": paused,
                      "pause_reason": pause_reason, "remaining": sum(1 for _ in pending), "manifest": st,
                      "complete": complete}), flush=True)
    if os.path.exists(pid_path):
        os.remove(pid_path)
    return 0 if complete else 3


if __name__ == "__main__":
    sys.exit(main())
