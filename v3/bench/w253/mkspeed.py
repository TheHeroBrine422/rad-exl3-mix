#!/usr/bin/env python3
"""mkspeed.py -> list-speed.txt: one line per speed row: ENV BUILD TAG RAD EMB DF ML BENCHARGS  (run by runspeed.sh).
Row type A: long contexts, one sequence slot (prefill 2k / 8k / 16k, decode batch 1 at ctx 0 and 8k); row type B: batches 4 / 8 at ctx 0, 8 slots."""
files = [("v3-2.00-he", "rel/host-emb/qwen3.8-27b-exl3-v3-2.00bpw.rad", "ram"), ("v3-2.00-vr", "rel/vram/qwen3.8-27b-exl3-v3-2.00bpw.rad", "vram"),
         ("v3-3.00-he", "rel/host-emb/qwen3.8-27b-exl3-v3-3.00bpw.rad", "ram"), ("v3-3.00-vr", "rel/vram/qwen3.8-27b-exl3-v3-3.00bpw.rad", "vram")]
def rows(order, fs):
    for n, p, e in fs:
        for df in ("on", "off"):
            for t, env, ml, args in (("A", "NSEQ=2", 16448, "--pf 2k,8k,16k --dec1 0,8k --batches ''"), ("B", "NSEQ=8", 4096, "--pf '' --dec1 '' --batches 4,8")):
                for b in order:
                    yield f"{env} {b} sp-{b}-{n}-df{df}-{t}{'-r2' if order[0]=='oot' else ''} {p} {e} {df} {ml} {args}"
with open("list-speed.txt", "w") as f:
    for l in rows(("ours", "oot"), files): f.write(l + "\n")
    for l in rows(("oot", "ours"), files[:2]): f.write(l + "\n")
