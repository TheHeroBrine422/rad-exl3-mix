#!/usr/bin/env python3
"""sumspeed.py [BUILD ...] -- w256: pull finished speed rows (dad1 /data/w256/res/sp-*.done: jsonl, smi.csv, vram.txt, yaml, serve.log head)
into data/w256/res/ and print markdown tables per (file, DFlash2): prefill tok/s, decode ms/step (and tok/s, tokens / step, acceptance with
DFlash2), batch 4 / 8 aggregate tok/s and ms/step; medians of the timed runs over every pass of the cell (-r2 = the reversed pass) with
min-max, ratios against the first BUILD (default main), mean card power / sclk of the row."""
import csv, glob, json, os, re, statistics as st, subprocess, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data/w256/res"); os.makedirs(D, exist_ok=True)
SSH = ["/workspace/rad-local/bin/ssh-dad1.sh"]
BUILDS = sys.argv[1:] or ["main", "wpe", "ks"]
def run(c): return subprocess.run(SSH + [c], capture_output=True).stdout
for t in run("cd /data/w256/res && ls sp-*.done 2>/dev/null").decode().split():
    tag = t[:-5]
    for ext in (".jsonl", ".smi.csv", ".vram.txt", ".yaml"):
        p = f"{D}/{tag}{ext}"
        if not os.path.exists(p): open(p, "wb").write(run(f"cat /data/w256/res/{tag}{ext}"))
    p = f"{D}/{tag}.serve.head"
    if not os.path.exists(p): open(p, "wb").write(run(f"grep -h 'static weights\\|kv cache  \\|activation arena\\|weights by tier\\|^I VRAM budget\\|card total\\|already held\\|claimable' /data/w256/res/{tag}.serve.log | head -12"))
def med(v): return st.median(v) if v else None
def fmt(v, n=1):
    if not v: return "–"
    return f"{st.median(v):.{n}f} [{min(v):.{n}f}–{max(v):.{n}f}]" if len(v) > 1 else f"{v[0]:.{n}f}"
cells = {}
for jl in sorted(glob.glob(f"{D}/sp-*.jsonl")):
    tag = os.path.basename(jl)[:-6]
    m = re.match(r"sp-(.+?)-((?:he|vr)\d)-df(on|off)-([A-F])(-r\d)?$", tag)
    if not m: continue
    b, f, df, t, r2 = m.groups()
    c = cells.setdefault((f, df, b), {})
    for l in open(jl):
        r = json.loads(l)
        if r.get("warmup"): continue
        if r["kind"] == "prefill" and r.get("prefill_tok_s"): c.setdefault(f"pf {r['ctx']} tok/s", []).append(r["prefill_tok_s"])
        if r["kind"] == "prefill" and r.get("client_ttft_ms"): c.setdefault(f"pf {r['ctx']} client TTFT ms", []).append(r["client_ttft_ms"])
        if r["kind"] == "decode":
            if r.get("srv_ms_per_decode_step"): c.setdefault(f"dec {r['ctx']} ms/step", []).append(r["srv_ms_per_decode_step"])
            c.setdefault(f"dec {r['ctx']} tok/s", []).append(r.get("client_tok_s") or 0)
            if r.get("srv_tokens_per_decode_step") and df == "on": c.setdefault(f"dec {r['ctx']} tok/step", []).append(r["srv_tokens_per_decode_step"])
        if r["kind"] == "batch":
            if r.get("srv_ms_per_decode_step"): c.setdefault(f"b{r['batch']} ms/step", []).append(r["srv_ms_per_decode_step"])
            c.setdefault(f"b{r['batch']} agg tok/s", []).append(r["agg_tok_s"])
    sp = f"{D}/{tag}.smi.csv"
    if os.path.exists(sp):
        rows = list(csv.reader(open(sp)))
        if len(rows) > 2:
            h = rows[0]; pi = [i for i, x in enumerate(h) if "Power" in x]; si = [i for i, x in enumerate(h) if x.startswith("sclk clock speed")]
            pw, sc = [], []
            for x in rows[1:]:
                try: pw.append(float(x[pi[0]])); sc.append(float(re.search(r"\((\d+)", x[si[0]]).group(1)))
                except Exception: pass
            if pw: c.setdefault(f"W / MHz {t}", []).append(f"{st.mean(pw):.0f}/{st.mean(sc):.0f}")
keys = list(dict.fromkeys(k for c in cells.values() for k in c))
rr = lambda x, y: ('%.3f' % (med(x) / med(y))) if x and y and med(y) else '–'
for f in sorted(set(f for f, _, _ in cells)):
    for df in ("off", "on"):
        bs = [b for b in BUILDS if (f, df, b) in cells]
        if len(bs) < 1: continue
        base = bs[0]
        print(f"### {f}, DFlash2 {df}\n")
        print("| metric | " + " | ".join(bs) + " |" + "".join(f" {b} / {base} |" for b in bs[1:]))
        print("|---|" + "---|" * (2 * len(bs) - 1))
        for k in keys:
            vals = {b: cells[(f, df, b)].get(k) for b in bs}
            if not any(vals.values()): continue
            if k.startswith("W / MHz"):
                print(f"| {k} | " + " | ".join(" ".join(v) if v else "–" for v in vals.values()) + " |" + " |" * (len(bs) - 1)); continue
            n = 2 if "step" in k else 1
            print(f"| {k} | " + " | ".join(fmt(vals[b], n) for b in bs) + " |" + "".join(f" {rr(vals[b], vals[base])} |" for b in bs[1:]))
        print()
