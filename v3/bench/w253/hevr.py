#!/usr/bin/env python3
"""hevr.py [BUILD=oot] -- host-emb vs vram files on one build from data/w253/res-dad1 (run sumspeed.py dad1 first): per size and DFlash2 setting, medians of the timed
runs (pass 1 + reversed pass 2 pooled) for host-emb, vram and host-emb / vram; plus the server's static-weights line (VRAM the weights take) from the .serve.head files."""
import glob, json, os, re, statistics as st, sys
B = sys.argv[1] if len(sys.argv) > 1 else "oot"
D = "/workspace/rad-exl3-mix/data/w253/res-dad1"
def load(f, df):
    c = {}; heads = []
    for jl in sorted(glob.glob(f"{D}/sp-{B}-{f}-df{df}-[AB]*.jsonl")):
        if not re.search(rf"sp-{re.escape(B)}-{re.escape(f)}-df{df}-[AB](-r2|-s)?\.jsonl$", jl): continue
        for l in open(jl):
            r = json.loads(l)
            if r.get("warmup"): continue
            if r["kind"] == "prefill" and r.get("prefill_tok_s"): c.setdefault(f"prefill {r['ctx']} tok/s", []).append(r["prefill_tok_s"])
            if r["kind"] == "decode" and r.get("srv_ms_per_decode_step"):
                c.setdefault(f"decode {r['ctx']} ms/step", []).append(r["srv_ms_per_decode_step"])
                if df == "off": c.setdefault(f"decode {r['ctx']} tok/s", []).append(r["client_tok_s"])
            if r["kind"] == "batch": c.setdefault(f"batch {r['batch']} agg tok/s", []).append(r["agg_tok_s"])
    w = glob.glob(f"{D}/sp-{B}-{f}-df{df}-A.serve.head")
    if w:
        t = open(w[0]).read(); m = re.search(r"static weights\s+([\d.]+ \w+)", t); k = re.search(r"kv cache\s+([\d.]+ \w+)", t); a = re.search(r"already held\s+([\d.]+ \w+)", t)
        heads = [m and m.group(1), k and k.group(1), a and a.group(1)]
    return c, heads
for size in ("2.00", "3.00"):
    for df in ("on", "off"):
        he, hh = load(f"v3-{size}-he", df); vr, vh = load(f"v3-{size}-vr", df)
        if not he or not vr: continue
        print(f"### {B}, V3 {size}, DFlash2 {df}\n\n| metric | host-emb | vram | host-emb / vram |\n|---|---|---|---|")
        for k in dict.fromkeys(list(he) + list(vr)):
            a, b = he.get(k), vr.get(k)
            if a and b: print(f"| {k} | {st.median(a):.1f} | {st.median(b):.1f} | {st.median(a) / st.median(b):.3f} |")
        print(f"| server budget: static weights / kv cache / already held (DFlash2 {df}, 2-slot row) | {' / '.join(map(str, hh))} | {' / '.join(map(str, vh))} | |\n")
