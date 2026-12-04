#!/usr/bin/env python3
"""bench61.py -- w271 (w253's bench53.py + per-unit run counts, prefill tok/s on decode units, --model) end-to-end speed client for one running radiance server (OpenAI chat API, streaming; stdlib only: python3 -I).

  bench61.py --port P --prompts DIR --out FILE.jsonl --tag TAG --server-log LOG [--pf 2k,8k,32k] [--runs 3] [--dec1 0,8k]
             [--batches 4,8] [--gen 256] [--meta JSON] [--model q]
A unit is CTX[:RUNS[:WARMUPS]] (e.g. --dec1 0,8k,32k:2,128k:2:0 -- the 128k unit runs twice with no warm-up of its own).
Decode units also carry the prefill tok/s of their prompt (prompt tokens / the server's ttft), so one request measures both.

Adapted from decode176/bench.py (w138). Every request carries a fresh nonce line (no prefix-cache hit), temperature 0,
ignore_eos. One JSON line per measurement (warm-up runs marked "warmup": true; 1 warm-up + --runs timed per unit):
  kind=prefill  ctx C, max_tokens 2: prompt tokens, client TTFT, the server's own 'done ... ttft=' line, prefill tok/s = prompt / ttft
  kind=decode   ctx C (0 = a one-line prompt, 8k = prompt then decode), batch B = 1: ms/token (first -> last chunk) and the server's
                ms per decode step, tokens per decode step (> 1 with DFlash2), drafted / accepted token deltas
  kind=batch    B concurrent streams (ctx 0): per-stream tok/s, aggregate tok/s = all tokens / (first chunk of any -> last chunk of any),
                the server's ms per decode step and tokens per step
"""
import argparse, json, os, re, threading, time, urllib.request, uuid

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--prompts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--server-log")
ap.add_argument("--pf", default="2k,8k,32k")
ap.add_argument("--dec1", default="0,8k")
ap.add_argument("--batches", default="4,8")
ap.add_argument("--decc", default="")   # decode after a cached prefill: the prompt once with max_tokens 2, then again (same nonce: prefix-cache hit) with --gen
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--gen", type=int, default=256)
ap.add_argument("--meta", default="{}")
ap.add_argument("--model", default="q")
ap.add_argument("--prof", action="store_true")   # record the count of per-op timing tables in the server log around each unit (profwin.py)
a = ap.parse_args()
U = f"http://127.0.0.1:{a.port}"
META = json.loads(a.meta)
MK = ["radiance:engine_steps_decode_total", "radiance:engine_step_seconds_decode_total", "radiance:decode_tokens_total",
      "radiance:prefill_tokens_total", "radiance:draft_tokens_total", "radiance:draft_accepted_total"]


def metrics():
    txt = urllib.request.urlopen(U + "/metrics", timeout=10).read().decode()
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name = line.split("{")[0].split()[0]
        if name in MK and name not in out:
            out[name] = float(line.rsplit(None, 1)[-1])
    return out


def delta(m0, m1):
    d = {k: m1.get(k, 0) - m0.get(k, 0) for k in MK}
    sd, ss, dt = d[MK[0]], d[MK[1]], d[MK[2]]
    return {"srv_decode_steps": sd, "srv_ms_per_decode_step": 1e3 * ss / sd if sd else None,
            "srv_tokens_per_decode_step": dt / sd if sd else None, "srv_decode_tokens": dt,
            "srv_prefill_tokens": d[MK[3]], "srv_draft_tokens": d[MK[4]], "srv_draft_accepted": d[MK[5]]}


def stream(text, gen, nonce=None):
    """one streamed request -> (prompt_tokens, completion_tokens, t_send, chunk times)"""
    body = {"model": a.model, "messages": [{"role": "user", "content": f"[session {nonce or uuid.uuid4().hex}]\n" + text}], "max_tokens": gen,
            "temperature": 0, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); times, usage = [], None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            j = json.loads(d)
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices", []):
                dl = ch.get("delta", {})
                if (dl.get("content") or "") + (dl.get("reasoning_content") or dl.get("reasoning") or ""):
                    times.append(time.perf_counter())
    n = (usage or {}).get("completion_tokens", len(times))
    return (usage or {}).get("prompt_tokens"), n, t0, times


def srv_done(off):
    if not a.server_log:
        return None
    with open(a.server_log, "rb") as f:
        f.seek(off); new = f.read().decode(errors="replace")
    got = None
    for line in new.splitlines():
        m = re.search(r"done .*prompt=(\d+) \(cache (\d+)\) gen=(\d+)(?: reason=(\d+))?.*? ttft=([\d.]+)s ([\d.]+) tok/s ([\d.]+)s", line)
        if m:
            got = {"prompt": int(m.group(1)), "cache": int(m.group(2)), "gen": int(m.group(3)), "ttft_s": float(m.group(5)),
                   "tok_s": float(m.group(6)), "total_s": float(m.group(7))}
    return got


def ntab():
    if not (a.prof and a.server_log):
        return None
    n = 0
    with open(a.server_log, "rb") as f:
        for line in f:
            if line.startswith(b"per-op timing, rank 0"):
                n += 1
    return n


def logsize():
    return os.path.getsize(a.server_log) if a.server_log else 0


out = open(a.out, "a")


def emit(rec, msg):
    rec.update({"tag": a.tag, "utc": time.strftime("%FT%TZ", time.gmtime())}); rec.update(META)
    out.write(json.dumps(rec) + "\n"); out.flush(); print(f"{a.tag} {msg}", flush=True)


def prompt(c):
    return open(os.path.join(a.prompts, f"ctx-{c}.txt")).read()


def spec(u, runs):
    p = u.split(":")
    return p[0], int(p[1]) if len(p) > 1 else runs, int(p[2]) if len(p) > 2 else 1


def unit_single(kind, u, gen, runs):
    c, runs, warm = spec(u, runs)
    text = prompt(c)
    for i in range(1 - warm, runs + 1):
        m0, off, tb = metrics(), logsize(), ntab()
        pt, n, t0, ts = stream(text, gen)
        time.sleep(0.3); d = delta(m0, metrics())
        rec = {"kind": kind, "ctx": c, "batch": 1, "run": i, "warmup": i == 0, "prompt_tokens": pt, "completion_tokens": n, "tab": [tb, ntab()],
               "client_ttft_ms": 1e3 * (ts[0] - t0) if ts else None}
        if kind == "decode" and len(ts) > 1 and n > 1:
            rec["client_ms_per_token"] = 1e3 * (ts[-1] - ts[0]) / (n - 1); rec["client_tok_s"] = 1e3 / rec["client_ms_per_token"]
        rec.update(d); sd = srv_done(off); rec["srv_log"] = sd
        tt = sd["ttft_s"] if sd else (ts[0] - t0 if ts else None)
        rec["prefill_tok_s"] = pt / tt if tt and pt else None
        emit(rec, f"{kind} ctx {c} run {i}{' (warm)' if i == 0 else ''}: prompt {pt} ttft {rec['client_ttft_ms'] or 0:.0f} ms "
                  f"{'prefill %.0f tok/s ' % rec['prefill_tok_s'] if rec.get('prefill_tok_s') else ''}"
                  f"{'decode %.1f tok/s' % rec['client_tok_s'] if rec.get('client_tok_s') else ''} "
                  f"step {rec['srv_ms_per_decode_step'] or 0:.2f} ms x {rec['srv_tokens_per_decode_step'] or 0:.2f} tok")


def unit_decc(u, gen, runs):
    """decode at context c without its prefill in the same idle-to-idle window (the profile tables print at idle): prefill once, then the same
    prompt again from the prefix cache"""
    c, runs, warm = spec(u, runs)
    text = prompt(c)
    for i in range(1 - warm, runs + 1):
        nonce = uuid.uuid4().hex
        stream(text, 2, nonce); time.sleep(1.5)
        m0, off = metrics(), logsize()
        pt, n, t0, ts = stream(text, gen, nonce)
        time.sleep(1.5); d = delta(m0, metrics())
        rec = {"kind": "decc", "ctx": c, "batch": 1, "run": i, "warmup": i == 0, "prompt_tokens": pt, "completion_tokens": n,
               "client_ttft_ms": 1e3 * (ts[0] - t0) if ts else None}
        rec.update(d); rec["srv_log"] = srv_done(off)
        emit(rec, f"decc ctx {c} run {i}: prompt {pt} (cache {(rec['srv_log'] or {}).get('cache')}) step {rec['srv_ms_per_decode_step'] or 0:.2f} ms x {rec['srv_tokens_per_decode_step'] or 0:.2f} tok")


def unit_batch(u, runs, gen):
    b, runs, warm = spec(u, runs); b = int(b)
    text = prompt("0")
    for i in range(1 - warm, runs + 1):
        res = [None] * b

        def w(k):
            res[k] = stream(text, gen)
        m0 = metrics(); tb = ntab(); ths = [threading.Thread(target=w, args=(k,)) for k in range(b)]
        for t in ths: t.start()
        for t in ths: t.join()
        time.sleep(0.3); d = delta(m0, metrics())
        first = min(r[3][0] for r in res if r[3]); last = max(r[3][-1] for r in res if r[3])
        ntok = sum(r[1] for r in res)
        per = [1e3 / (1e3 * (r[3][-1] - r[3][0]) / (r[1] - 1)) for r in res if len(r[3]) > 1 and r[1] > 1]
        rec = {"kind": "batch", "ctx": "0", "batch": b, "run": i, "warmup": i == 0, "completion_tokens": ntok, "tab": [tb, ntab()],
               "agg_tok_s": ntok / (last - first), "per_stream_tok_s": per, "wall_s": last - first}
        rec.update(d)
        emit(rec, f"batch {b} run {i}{' (warm)' if i == 0 else ''}: aggregate {rec['agg_tok_s']:.1f} tok/s, per stream {sum(per)/len(per):.1f}, "
                  f"step {rec['srv_ms_per_decode_step'] or 0:.2f} ms x {rec['srv_tokens_per_decode_step'] or 0:.2f} tok")


stream(prompt("0"), 16)   # first request after load (graph captures, lazy init)
for c in a.pf.split(","):
    if c: unit_single("prefill", c, 2, a.runs)
for c in a.dec1.split(","):
    if c: unit_single("decode", c, a.gen, a.runs)
for c in a.decc.split(","):
    if c: unit_decc(c, a.gen, a.runs)
for b in a.batches.split(","):
    if b: unit_batch(b, a.runs, a.gen)
