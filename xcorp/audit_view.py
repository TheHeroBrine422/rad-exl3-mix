#!/usr/bin/env python3
"""audit_view.py ROOTS... --out DIR [--cpt 3.6] [--target-tokens 100000] [--min-tokens 80000]
       [--max-tokens 120000] [--session-list FILE] [--budget-tokens N] [--max-tool-chars 16000]

Build the pass-1 AUDIT VIEW from our own pi-session logs (local, never published).

Mirrors xcorp/audit_inventory_dedupe.py's exact-turn dedupe (sha256 of the rendered
turn, globally, in file order) and xcorp/pisess.py's active-branch rendering, but
uses a SIDECAR renderer that keeps the original JSONL line, event id, tool-call id,
field path and character span for every retained item. pisess.convert() drops ids,
so it cannot produce the exact raw pointers the audit requires.

Per deduped turn:
  - user / final assistant / assistant thinking / system text: kept verbatim
    (except pisess's inherited secret scrubbing and repeated-attached-file placeholder);
  - each tool call / tool result: short digest (name, command/path, status, 3-10 key
    lines, char/token counts) plus an exact raw_ref.

Chunks are per session/thread, target 80-120k estimated prompt tokens, never split a
turn. Outputs are written .part then renamed; finished chunks are skipped on restart.

Run with `python3 -P` from any cwd (xcorp/tokenize.py shadows stdlib tokenize when the
script directory is first on sys.path).
"""
import argparse, collections, glob, hashlib, importlib.util, json, math, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
PISESS_PATH = os.path.join(HERE, "pisess.py")


def load_pisess():
    spec = importlib.util.spec_from_file_location("pi_session_render_for_audit", PISESS_PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def compact_ref(r):
    """Short, exact, human-readable pointer. Long enough to reopen one event/field."""
    s = "%s:L%d:ev=%s" % (r["file"], r["line"], r["event"])
    if r.get("tool_call"):
        s += ":call=%s" % r["tool_call"]
    if r.get("field"):
        s += ":field=%s" % r["field"]
    a, b = r["chars"]
    s += ":chars=%d-%d" % (a, b)
    return s


def make_ref(rel, ev, line, field, text, tool_call=None):
    return {"file": rel, "line": line, "event": ev.get("id"), "message": ev.get("id"),
            "tool_call": tool_call, "field": field, "chars": [0, len(text or "")],
            "chars_basis": "raw_field", "ref": ""}


def _finalize_ref(ref):
    ref["ref"] = compact_ref(ref)
    return ref


def key_lines(text, n=8, width=200):
    """3-10 informative lines (head + tail) with exact char spans in `text`."""
    if not text:
        return []
    spans, pos = [], 0
    for ln in text.split("\n"):
        spans.append((ln, pos, pos + len(ln)))
        pos += len(ln) + 1
    good = [(ln, a, b) for ln, a, b in spans if ln.strip()]
    if not good:
        good = spans[:1]
    if len(good) <= n:
        picked = good
    else:
        h = max(1, n // 2)
        picked = good[:h] + [(None, None, None)] + good[-(n - h):]
    out = []
    for ln, a, b in picked:
        if ln is None:
            out.append(("[%d lines omitted]" % (len(good) - n), None, None))
            continue
        s = ln if len(ln) <= width else ln[:width // 2] + " ... " + ln[-width // 2:]
        out.append((s, a, b))
    return out


def digest_tool_call(args, name, ref):
    ja = json.dumps(args, ensure_ascii=False, sort_keys=True)
    bits = ["tool_call name=%s args_chars=%d est_tokens=%d" % (
        name, len(ja), math.ceil(len(ja) / 3.6)), "raw_ref=" + ref["ref"]]
    for k, v in (args.items() if isinstance(args, dict) else [("input", args)]):
        s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        if len(s) > 260:
            s = s[:200] + " ... " + s[-60:]
        bits.append("  %s: %s" % (k, s.replace("\n", " ")))
    return "\n".join(bits)


def digest_tool_result(text, call_id, is_error, dur_ms, ref):
    lines = key_lines(text, n=8, width=200)
    bits = ["tool_result call=%s status=%s duration_ms=%s chars=%d est_tokens=%d lines=%d" % (
        call_id or "?", "error" if is_error else "ok", dur_ms, len(text or ""),
        math.ceil(len(text or "") / 3.6), len((text or "").split("\n"))),
        "raw_ref=" + ref["ref"]]
    for s, a, b in lines:
        if a is None:
            bits.append("  " + s)
        else:
            bits.append("  [chars %d-%d] %s" % (a, b, s))
    return "\n".join(bits)


def render_with_refs(path, root, max_tool, pisess):
    """Mirror pisess.convert() exactly for the dedupe hash, but also return refs.

    Returns (msgs, refs): msgs is byte-for-byte the same structure as
    pisess.convert(path, max_tool)[0]; refs[i] describes where msgs[i]'s text came
    from and carries per-tool-call refs.
    """
    events = []
    with open(path, errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            try:
                e = json.loads(line)
            except Exception:
                continue
            e["_line"] = line_no
            events.append(e)
    act = pisess.active_path(events)
    rel = os.path.relpath(path, root)
    msgs, refs = [], []
    for e in act:
        ln = e["_line"]
        t = e.get("type")
        if t == "custom_message":
            raw = str(e.get("content", ""))
            msgs.append({"role": "user", "content": pisess.scrub(raw)})
            refs.append({"role": "user", "items": [_finalize_ref(
                make_ref(rel, e, ln, "content", raw))]})
            continue
        if t != "message":
            continue
        m = e.get("message") or {}
        r = m.get("role")
        if r == "user":
            raw = pisess.texts(m.get("content"))
            s = pisess.dedupe_files(raw)
            if not s.strip():
                continue
            msgs.append({"role": "user", "content": pisess.scrub(s)})
            refs.append({"role": "user", "items": [_finalize_ref(
                make_ref(rel, e, ln, "message.content", raw))]})
        elif r == "bashExecution":
            cmd = m.get("command", "")
            out = m.get("output", "")
            s = "$ %s\n%s" % (cmd, pisess.clip(out, max_tool))
            msgs.append({"role": "user", "content": pisess.scrub(s)})
            refs.append({"role": "user", "items": [
                _finalize_ref(make_ref(rel, e, ln, "message.command", cmd)),
                _finalize_ref(make_ref(rel, e, ln, "message.output", out))]})
        elif r == "assistant":
            think, text, calls = [], [], []
            item_refs = {"thinking": [], "text": [], "tool_calls": []}
            for i, p in enumerate(m.get("content") or []):
                pt = p.get("type")
                if pt == "thinking" and p.get("thinking"):
                    think.append(p["thinking"])
                    item_refs["thinking"].append(_finalize_ref(make_ref(
                        rel, e, ln, "message.content[%d].thinking" % i, p["thinking"])))
                elif pt == "text" and p.get("text"):
                    text.append(p["text"])
                    item_refs["text"].append(_finalize_ref(make_ref(
                        rel, e, ln, "message.content[%d].text" % i, p["text"])))
                elif pt == "toolCall":
                    args = p.get("arguments") or {}
                    if not isinstance(args, dict):
                        args = {"input": args}
                    args = json.loads(pisess.scrub(json.dumps(args)))
                    cid = p.get("id", "tool")
                    name = p.get("name", "tool")
                    calls.append({"type": "function", "function": {"name": name, "arguments": args}})
                    cr = _finalize_ref(make_ref(
                                                rel, e, ln, "message.content[%d].arguments" % i,
                                                json.dumps(args, ensure_ascii=False), tool_call=cid))
                    item_refs["tool_calls"].append({
                        "name": name, "id": cid, "ref": cr,
                        "digest": digest_tool_call(args, name, cr)})
            if not (think or text or calls):
                continue
            a = {"role": "assistant", "content": pisess.scrub("\n\n".join(text))}
            if think:
                a["reasoning_content"] = pisess.scrub("\n\n".join(think))
            if calls:
                a["tool_calls"] = calls
            msgs.append(a)
            refs.append({"role": "assistant", "items": item_refs})
        elif r == "toolResult":
            raw = pisess.texts(m.get("content"))
            clipped = pisess.clip(raw, max_tool)
            msgs.append({"role": "tool", "content": pisess.scrub(clipped)})
            cid = m.get("toolCallId")
            tr = _finalize_ref(make_ref(rel, e, ln, "message.content", raw, tool_call=cid))
            refs.append({"role": "tool", "items": [{
                "name": m.get("toolName", "tool"), "id": cid, "ref": tr,
                "is_error": bool(m.get("isError")), "duration_ms": m.get("durationMs"),
                "digest": digest_tool_result(clipped, cid, bool(m.get("isError")),
                                             m.get("durationMs"), tr)}]})
    return msgs, refs


def turns_with_refs(msgs, refs):
    """Same split as pisess.turns(), with refs aligned."""
    out, cur, cur_r = [], [], []
    for m, r in zip(msgs, refs):
        if m["role"] == "user" and cur and any(x["role"] != "user" for x in cur):
            out.append((cur, cur_r))
            cur, cur_r = [], []
        cur.append(m); cur_r.append(r)
    if cur:
        out.append((cur, cur_r))
    return out


def classify_first_user(path, classify_fn):
    # Same classifier input as audit_classify.py (first user text, first 500 events).
    txt = ""
    with open(path, errors="replace") as f:
        for i, line in enumerate(f):
            if i > 500:
                break
            try:
                e = json.loads(line)
            except Exception:
                continue
            m = e.get("message") or {}
            if m.get("role") != "user":
                continue
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
            txt = (c or "")[:2000]
            break
    return classify_fn(txt)


PRIORITY = {"lead": 1, "worker": 1, "idea": 2, "mining": 3, "watchdog": 3}


def item_lines(tu, tu_r, cls, priority, session, digest_items):
    """Render one deduped turn into audit-view lines; return (lines, est_tokens, n_items)."""
    lines = []
    for m, r in zip(tu, tu_r):
        role = m["role"]
        content = m.get("content") or ""
        if isinstance(content, list):
            content = "".join(str(x) for x in content)
        if role == "user":
            for x in r["items"]:
                lines.append("[USER ref=%s class=%s priority=%d]" % (x["ref"], cls, priority))
            lines.append(content)
            lines.append("[/USER]")
            digest_items.append({"kind": "user", "ref": r["items"][0]["ref"],
                                 "chars": len(content), "session": session})
        elif role == "assistant":
            th = m.get("reasoning_content") or ""
            if th:
                for x in r["items"]["thinking"]:
                    lines.append("[THINKING ref=%s]" % x["ref"])
                lines.append(th)
                lines.append("[/THINKING]")
                digest_items.append({"kind": "thinking", "ref": r["items"]["thinking"][0]["ref"],
                                     "chars": len(th), "session": session})
            if content:
                for x in r["items"]["text"]:
                    lines.append("[ASSISTANT_FINAL ref=%s]" % x["ref"])
                lines.append(content)
                lines.append("[/ASSISTANT_FINAL]")
                digest_items.append({"kind": "assistant", "ref": r["items"]["text"][0]["ref"],
                                     "chars": len(content), "session": session})
            for c in r["items"]["tool_calls"]:
                lines.append("[TOOL_DIGEST kind=call ref=%s]" % c["ref"]["ref"])
                lines.append(c["digest"])
                lines.append("[/TOOL_DIGEST]")
                digest_items.append({"kind": "tool_digest", "ref": c["ref"]["ref"],
                                     "chars": len(c["digest"]), "session": session})
        elif role == "tool":
            c = r["items"][0]
            lines.append("[TOOL_DIGEST kind=result ref=%s]" % c["ref"]["ref"])
            lines.append(c["digest"])
            lines.append("[/TOOL_DIGEST]")
            digest_items.append({"kind": "tool_digest", "ref": c["ref"]["ref"],
                                 "chars": len(c["digest"]), "session": session})
        elif role == "system":
            for x in r["items"]:
                lines.append("[SYSTEM ref=%s]" % x["ref"])
            lines.append(content)
            lines.append("[/SYSTEM]")
    body = "\n".join(lines)
    return lines, math.ceil(len(body) / 3.6), len(lines)


def write_json_part(obj, final):
    payload = json.dumps(obj, ensure_ascii=False, indent=1)
    if os.path.exists(final):
        try:
            with open(final, encoding="utf-8") as f:
                if f.read() == payload:
                    return
        except Exception:
            pass
    part = final + ".part"
    with open(part, "w", encoding="utf-8") as f:
        f.write(payload)
    os.replace(part, final)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpt", type=float, default=3.6)
    ap.add_argument("--target-tokens", type=int, default=100000)
    ap.add_argument("--min-tokens", type=int, default=80000)
    ap.add_argument("--max-tokens", type=int, default=120000)
    ap.add_argument("--max-tool-chars", type=int, default=16000)
    ap.add_argument("--session-list", default=None,
                    help="JSON array of session paths to include (stratified smoke sample)")
    ap.add_argument("--budget-tokens", type=int, default=0,
                    help="stop after this many estimated view tokens (0 = no cap)")
    a = ap.parse_args()

    pisess = load_pisess()
    spec2 = importlib.util.spec_from_file_location("pi_session_classify_for_audit",
                                                   os.path.join(HERE, "audit_classify.py"))
    classifier = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(classifier)

    if a.session_list:
        files = [p if os.path.isabs(p) else os.path.join(os.getcwd(), p)
                 for p in json.load(open(a.session_list))]
    else:
        # Enumerate roots in the order given (dedupe keeps the first copy of a turn),
        # sorted within each root for reproducibility. No root is skipped.
        files = []
        for root in a.roots:
            files.extend(sorted(glob.glob(f"{root}/**/*.jsonl", recursive=True)))

    os.makedirs(os.path.join(a.out, "chunks"), exist_ok=True)
    seen = set()
    # Restart: reconstruct the manifest from finished chunk files; never clobber it.
    existing = {}
    for fp in glob.glob(os.path.join(a.out, "chunks", "*.json")):
        try:
            o = json.load(open(fp))
            existing[o["chunk_id"]] = {"chunk_id": o["chunk_id"],
                                        "file": "chunks/" + os.path.basename(fp),
                                        "session": o["session"], "class": o["class"],
                                        "priority": o["priority"],
                                        "est_tokens": o["est_tokens"],
                                        "n_items": o["n_items"],
                                        "root": o.get("root", "unknown")}
        except Exception:
            continue
    chunks = [existing[k] for k in sorted(existing)]
    spent = 0
    stats = collections.Counter()
    by_root = collections.defaultdict(collections.Counter)
    by_class = collections.defaultdict(collections.Counter)
    cur = None  # {"lines": [], "tokens": 0, "items": [], "session": ..., "cls": ..., ...}

    def root_for(path):
        ap = os.path.abspath(path)
        for r in a.roots:
            ar = os.path.abspath(r)
            if os.path.commonpath([ar, ap]) == ar:
                return r
        return os.path.dirname(os.path.dirname(path))

    def close_chunk():
        nonlocal cur
        if cur is None:
            return
        cid = cur["id"]
        final = os.path.join(a.out, "chunks", cid + ".json")
        if os.path.exists(final):
            try:
                json.load(open(final))
                stats["chunks_skipped"] += 1
                cur = None
                return
            except Exception:
                pass
        header = ("=== AUDIT VIEW chunk=%s session=%s class=%s priority=%d est_tokens=%d ===\n"
                  "Rule: report MISSED IMPROVEMENTS only. Never infer intent/sabotage. "
                  "If a finding depends on collapsed tool output, mark needs_raw_rereview "
                  "and give an exact raw pointer; do not guess.\n" % (
                      cid, cur["session"], cur["cls"], cur["priority"], cur["tokens"]))
        prompt = header + "\n".join(cur["lines"])
        obj = {"chunk_id": cid, "session": cur["session"], "class": cur["cls"],
               "root": cur["root"], "priority": cur["priority"],
               "est_tokens": cur["tokens"],
               "n_items": len(cur["items"]), "view_items": cur["items"], "prompt": prompt}
        write_json_part(obj, final)
        chunks.append({"chunk_id": cid, "file": "chunks/" + cid + ".json",
                       "session": cur["session"], "class": cur["cls"],
                       "root": cur["root"], "priority": cur["priority"],
                       "est_tokens": cur["tokens"], "n_items": len(cur["items"])})
        stats["chunks"] += 1
        by_root[cur["root"]]["chunks"] += 1
        by_root[cur["root"]]["est_tokens"] += cur["tokens"]
        by_class[cur["cls"]]["chunks"] += 1
        cur = None

    for path in files:
        if a.budget_tokens and spent >= a.budget_tokens:
            break
        root = root_for(path)
        by_root[root]["files"] += 1
        try:
            msgs, refs = render_with_refs(path, root, a.max_tool_chars, pisess)
        except Exception:
            stats["render_fail"] += 1
            by_root[root]["render_fail"] += 1
            continue
        if not any(m["role"] == "assistant" for m in msgs):
            stats["no_assistant"] += 1
            by_root[root]["no_assistant"] += 1
            continue
        cls = classify_first_user(path, classifier.classify)
        priority = PRIORITY.get(cls, 3)
        session = os.path.relpath(path, root)
        sid = hashlib.sha256(session.encode()).hexdigest()[:10]
        stats["files_usable"] += 1
        by_root[root]["files_usable"] += 1
        by_class[cls]["files_usable"] += 1
        for ti, (tu, tu_r) in enumerate(turns_with_refs(msgs, refs)):
            h = hashlib.sha256(json.dumps(tu, sort_keys=True).encode()).hexdigest()
            if h in seen:
                stats["turns_dup"] += 1
                by_root[root]["turns_dup"] += 1
                continue
            seen.add(h)
            stats["turns"] += 1
            by_root[root]["turns"] += 1
            by_class[cls]["turns"] += 1
            items = []
            lines, ntok, _ = item_lines(tu, tu_r, cls, priority, session, items)
            if cur is None:
                cur = {"id": "a%s-%04d" % (sid, ti), "lines": [], "tokens": 0, "items": [],
                       "session": session, "cls": cls, "priority": priority, "root": root}
            if cur["lines"] and cur["tokens"] + ntok > a.max_tokens:
                close_chunk()
                if a.budget_tokens and spent >= a.budget_tokens:
                    break
                cur = {"id": "a%s-%04d" % (sid, ti), "lines": [], "tokens": 0, "items": [],
                       "session": session, "cls": cls, "priority": priority, "root": root}
            cur["lines"].extend(lines)
            cur["tokens"] += ntok
            cur["items"].extend(items)
            by_class[cls]["est_tokens"] += ntok
            spent += ntok
            if a.budget_tokens and spent >= a.budget_tokens:
                close_chunk()
                break
        close_chunk()
    if cur is not None:
        close_chunk()
    manifest_stats = dict(stats)
    manifest_stats["by_root"] = {r: dict(by_root[r]) for r in a.roots}
    manifest_stats["by_class"] = {c: dict(by_class[c]) for c in sorted(by_class)}
    manifest = {"generated_by": "xcorp/audit_view.py", "cpt": a.cpt,
                "roots": a.roots,
                "target_tokens": [a.min_tokens, a.max_tokens],
                "dedupe": "sha256(json.dumps(turn, sort_keys=True)) exact-turn, like audit_inventory_dedupe.py",
                "priority_map": PRIORITY, "stats": manifest_stats, "chunks": chunks,
                "total_est_tokens": sum(c["est_tokens"] for c in chunks)}
    write_json_part(manifest, os.path.join(a.out, "manifest.json"))
    print(json.dumps({"roots": a.roots, "by_root": manifest_stats["by_root"],
                      "by_class": manifest_stats["by_class"], "stats": dict(stats),
                      "chunks": len(chunks), "total_est_tokens": manifest["total_est_tokens"]}))


if __name__ == "__main__":
    main()
