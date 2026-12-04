#!/usr/bin/env python3
"""sum61.py [--nopull] [--files q2,q6] BUILD.. -- w261: pull finished speed rows (box2 /data/q27/w261/res/sp-*.done: jsonl, smi.csv, vram.txt,
yaml, serve.log budget lines) into data/w261/res/ and print one markdown table per (file, TP): metric x build, medians of the timed runs over
every pass of the cell [min-max], ratios against the first BUILD. Step time = the server's ms per decode step (DFlash2 on: tokens / step shown
separately; aggregate tok/s for batches). Prefill tok/s = prompt tokens / the client's TTFT (the server's ttft line has 10 ms resolution)."""
import csv, glob, json, os, re, statistics as st, subprocess, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/w261/res"); os.makedirs(D, exist_ok=True)
SSH = ["/workspace/rad-local/bin/ssh-box2.sh"]; W = "/data/q27/w261"
args = sys.argv[1:]; pull = True; only = None
if args and args[0] == "--nopull": pull = False; args = args[1:]
if args and args[0] == "--files": only = args[1].split(","); args = args[2:]
BUILDS = args or ["main", "head"]
def run(c): return subprocess.run(SSH + [c], capture_output=True).stdout
if pull:
    have = set(os.path.basename(p)[:-6] for p in glob.glob(f"{D}/sp-*.jsonl"))
    new = [t[:-5] for t in run(f"cd {W}/res && ls sp-*.done 2>/dev/null").decode().split() if t[:-5] not in have]
    if new:
        tar = run(f"cd {W}/res && for t in {' '.join(new)}; do grep -h 'static weights\\|kv cache  \\|activation arena\\|weights by tier\\|card total\\|already held\\|claimable' $t.serve.log | head -12 > $t.serve.head; done; tar c " + " ".join(f"{t}.jsonl {t}.smi.csv {t}.vram.txt {t}.yaml {t}.serve.head" for t in new) + " 2>/dev/null")
        subprocess.run(["tar", "x", "-C", D], input=tar)
def med(v): return st.median(v) if v else None
def fmt(v, n=1):
    if not v: return "–"
    return f"{st.median(v):.{n}f} [{min(v):.{n}f}–{max(v):.{n}f}]" if len(v) > 1 else f"{v[0]:.{n}f}"
cells = {}
for jl in sorted(glob.glob(f"{D}/sp-*.jsonl")):
    tag = os.path.basename(jl)[:-6]
    m = re.match(r"sp-(.+?)-([qg]\d+)-tp(\d)-df(on|off)-([A-G])(-r\d+)?$", tag)
    if not m: continue
    b, f, tp, df, t, _ = m.groups()
    c = cells.setdefault((f, tp, b), {})
    for l in open(jl):
        r = json.loads(l)
        if r.get("warmup"): continue
        d = "DF on" if df == "on" else "DF off"
        if r["kind"] in ("prefill", "decode") and r.get("prefill_tok_s") and r["ctx"] != "0":
            if r["ctx"] in ("200", "400"):
                if df == "off" and r.get("client_ttft_ms"): c.setdefault(f"TTFT ~{ {'200': 180, '400': 320}[r['ctx']] } tok, ms (client)", []).append(r["client_ttft_ms"])
            elif r.get("client_ttft_ms"): c.setdefault(f"prefill {r['ctx']} tok/s, {d}", []).append(1e3 * r["prompt_tokens"] / r["client_ttft_ms"])
        if r["kind"] == "decode":
            if r.get("srv_ms_per_decode_step"): c.setdefault(f"decode b1 ctx {r['ctx']} ms/step, {d}", []).append(r["srv_ms_per_decode_step"])
            if df == "on":
                if r.get("srv_tokens_per_decode_step"): c.setdefault(f"decode b1 ctx {r['ctx']} tok/step, {d}", []).append(r["srv_tokens_per_decode_step"])
                c.setdefault(f"decode b1 ctx {r['ctx']} tok/s, {d}", []).append(r.get("client_tok_s") or 0)
        if r["kind"] == "batch":
            if r.get("srv_ms_per_decode_step"): c.setdefault(f"b{r['batch']} ms/step, {d}", []).append(r["srv_ms_per_decode_step"])
            c.setdefault(f"b{r['batch']} agg tok/s, {d}", []).append(r["agg_tok_s"])
            if df == "on" and r.get("srv_draft_tokens"):
                c.setdefault(f"b{r['batch']} accepted / drafted, {d}", []).append(r["srv_draft_accepted"] / r["srv_draft_tokens"])
                if r.get("srv_tokens_per_decode_step"): c.setdefault(f"b{r['batch']} tok/step, {d}", []).append(r["srv_tokens_per_decode_step"])
def order(k):
    g = 0 if k.startswith("TTFT") else 1 if k.startswith("prefill") else 2 if k.startswith("decode") else 3
    cx = re.search(r"(?:ctx |prefill |^b|~)(\d+)(k?)", k); n = int(cx.group(1)) * (1000 if cx.group(2) else 1) if cx else 0
    return (g, "on" in k.split(",")[-1], n, k)
rr = lambda x, y: ('%.3f' % (med(x) / med(y))) if x and y and med(y) else '–'
for f, tp in sorted(set((f, tp) for f, tp, _ in cells)):
    if only and f not in only: continue
    bs = [b for b in BUILDS if (f, tp, b) in cells]
    if not bs: continue
    base = bs[0]; keys = sorted(set(k for b in bs for k in cells[(f, tp, b)]), key=order)
    print(f"### {f}, TP{tp}\n")
    print("| metric | " + " | ".join(bs) + " |" + "".join(f" {b} / {base} |" for b in bs[1:]))
    print("|---|" + "---|" * (2 * len(bs) - 1))
    for k in keys:
        vals = {b: cells[(f, tp, b)].get(k) for b in bs}
        n = 3 if "accepted" in k else 2 if "step" in k else 1
        print(f"| {k} | " + " | ".join(fmt(vals[b], n) for b in bs) + " |" + "".join(f" {rr(vals[b], vals[base])} |" for b in bs[1:]))
    print()
