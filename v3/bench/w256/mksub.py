#!/usr/bin/env python3
"""mksub.py SRC_GOLDEN DST_GOLDEN STEP [OFFSET] -- every STEP-th document (from OFFSET; w256) of a radiance-kld-top-1 golden slice (rows re-based).
w253: j217 is on box2 behind a ~0.1-1 MB/s tunnel; jc228 (retired judge, valid for screens) is already on dad1, so cut a small part of it."""
import json, sys, os
import numpy as np
src, dst, step = sys.argv[1], sys.argv[2], int(sys.argv[3]); off = int(sys.argv[4]) if len(sys.argv) > 4 else 0
m = json.load(open(f"{src}/kld.json"))
top = np.memmap(f"{src}/top.bin", np.uint8, "r").reshape(m["rows"], -1)
rows = np.memmap(f"{src}/rows.f32", np.uint8, "r").reshape(m["rows"], -1)
gen = np.fromfile(f"{src}/gen.u8", np.uint8)
tok = np.fromfile(f"{src}/tokens.i32", np.int32)
os.makedirs(dst, exist_ok=True)
toff = 0
keep = []
for i, d in enumerate(m["docs"]):
    if i % step == off: keep.append((d, toff))
    toff += d["tokens"]
assert toff == len(tok), (toff, len(tok))
ft, fr, fg, fk = (open(f"{dst}/{n}.part", "wb") for n in ("tokens.i32", "rows.f32", "gen.u8", "top.bin"))
row0, nd = 0, []
for d, o in keep:
    k = d["tokens"] - 1 - d["score_from"]; s = slice(d["row0"], d["row0"] + k)
    ft.write(tok[o:o + d["tokens"]].tobytes()); fr.write(rows[s].tobytes()); fg.write(gen[s].tobytes()); fk.write(top[s].tobytes())
    e = dict(d); e["row0"] = row0; nd.append(e); row0 += k
for f in (ft, fr, fg, fk): f.close()
for n in ("tokens.i32", "rows.f32", "gen.u8", "top.bin"): os.rename(f"{dst}/{n}.part", f"{dst}/{n}")
o = {k: v for k, v in m.items() if k != "docs"}; o["rows"] = row0; o["docs"] = nd
json.dump(o, open(f"{dst}/kld.json", "w"), indent=1)
print("docs", len(nd), "rows", row0, "gen rows", int(sum(gen[d["row0"]:d["row0"]+d["tokens"]-1-d["score_from"]].sum() for d,_ in keep)))
