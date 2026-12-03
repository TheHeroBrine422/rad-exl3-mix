#!/usr/bin/env python3
"""compact.py [SPEED.md] -- the headline columns (ours / oot / oot-fix / oot-fix2, medians) of speed-dad1.md (sumspeed.py output) as small markdown tables per file and DFlash2 setting."""
import re, sys
src = sys.argv[1] if len(sys.argv) > 1 else "/workspace/rad-exl3-mix/data/w253/speed-dad1.md"
want = ["pf 2k", "pf 8k", "pf 16k", "dec 0 ms/step", "dec 0 tok/s", "dec 8k ms/step", "b4 ms/step", "b4 agg tok/s", "b8 ms/step", "b8 agg tok/s", "dec 0 tok/step", "dec 0 accept"]
cols = ["ours", "oot", "oot-fix", "oot-fix2"]
for blk in open(src).read().split("\n### ")[1:]:
    lines = blk.split("\n"); title = lines[0]
    hdr = [c.strip() for c in lines[2].strip("|").split("|")]
    use = [c for c in cols if c in hdr]
    print(f"**{title}**\n\n| metric | " + " | ".join(use) + " | oot / ours |" + "".join(f" {c} / ours |" for c in use[2:]) + "\n|---|" + "---|" * (len(use) + 1 + len(use[2:])))
    rows = {}
    for l in lines[4:]:
        c = [x.strip() for x in l.strip("|").split("|")]
        if len(c) == len(hdr): rows[c[0]] = dict(zip(hdr, c))
    for k in want:
        if k not in rows: continue
        d = rows[k]
        f = lambda v: v.split(" ")[0]
        print(f"| {k} | " + " | ".join(f(d.get(c, "–")) for c in use) + f" | {d['oot / ours']} |" + "".join(f" {d.get(f'{c} / ours', '–')} |" for c in use[2:]))
    print()
