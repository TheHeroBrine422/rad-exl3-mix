#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkdiag186.py PLAN.json OUTDIR -- build #186's diagnostic golden (ds8, python -I with the search venv).

1. golden_pick.py (w131's) on each parent golden (the plan's docs[].dir: golden-ver3-8k, golden-t183, golden-s171a..d,
   golden-s173a..f; combined calib + xcorp goldens) with the plan's document indices -> OUTDIR/parts/<parent>/.
2. Concatenate them into OUTDIR (tokens.i32, top.bin, rows.f32, gen.u8, kld.json). golden_pick writes the parent's
   index into docs[].orig; this script restores the parent's own orig (the calib index for calib docs, the xcorp index
   for xcorp docs) and adds parent / pidx / part / set / calib / pool / script to every document.
3. genmask181.py make OUTDIR: the challenge's gen mask, intersected with the parents' masks (genmask writes in place).

The corpus argument of golden_pick: golden-ver3-8k's own corpus lines; a stub of '{}' lines for the other parents
(their corpus is a list of per-part jsonl files). The diagnostic golden is scored from token ids and reference rows,
never from the corpus text."""
import json, os, subprocess, sys

import numpy as np

PLAN, OUT = sys.argv[1], sys.argv[2]
TOK = "/data/q27/models/qwen38-27b-bf16"
GP = "/data/q27/w131/code/eval/golden_pick.py"
GM = "/data/q27/w131/genmask181.py"
plan = json.load(open(PLAN))["docs"]
os.makedirs(f"{OUT}/parts", exist_ok=True)
parts = []
for name in dict.fromkeys(d["golden"] for d in plan):
    sel = [d for d in plan if d["golden"] == name]
    gdir = sel[0]["dir"]
    assert all(d["dir"] == gdir for d in sel)
    if name == "golden-ver3-8k":
        corp = f"{gdir}.jsonl"
    else:
        corp = f"{OUT}/parts/{name}-corpus-stub.jsonl"
        open(corp, "w").write("{}\n" * len(json.load(open(f"{gdir}/kld.json"))["docs"]))
    sub = f"{OUT}/parts/{name}"
    idx = [str(d["idx"]) for d in sel]
    if not os.path.exists(f"{sub}/kld.json"):
        subprocess.run([sys.executable, "-I", GP, gdir, corp, sub, f"{sub}.corpus.jsonl", *idx], check=True)
    parts.append((name, gdir, sub, sel))

# -- concatenate
os.makedirs(OUT, exist_ok=True)
docs, tok_parts, top_parts, rw_parts, gen_parts, rows = [], [], [], [], [], 0
meta = None
for name, gdir, sub, sel in parts:
    m = json.load(open(f"{sub}/kld.json")); meta = meta or {k: v for k, v in m.items() if k not in ("docs", "rows")}
    parent = json.load(open(f"{gdir}/kld.json"))["docs"]
    assert len(m["docs"]) == len(sel)
    for d, p in zip(m["docs"], sel):
        pd = parent[p["idx"]]
        assert d["orig"] == p["idx"] and d["tokens"] <= pd["tokens"]
        nd = {"source": d["source"], "tokens": d["tokens"], "score_from": d["score_from"], "row0": rows,
              "orig": pd.get("orig"), "parent": name, "pidx": p["idx"], "part": p["part"] or "",
              "set": p["set"], "script": p["script"], "calib": p["calib"], "pool": p["pool"]}
        docs.append(nd); rows += d["tokens"] - 1 - d["score_from"]
    tok_parts.append(np.fromfile(f"{sub}/tokens.i32", np.int32)); top_parts.append(np.fromfile(f"{sub}/top.bin", np.uint8))
    rw_parts.append(np.fromfile(f"{sub}/rows.f32", np.float32).reshape(-1, 3)); gen_parts.append(np.fromfile(f"{sub}/gen.u8", np.uint8))
tok = np.concatenate(tok_parts); top = np.concatenate(top_parts); rw = np.concatenate(rw_parts); gen = np.concatenate(gen_parts)
assert rw.shape[0] == rows == gen.shape[0] and top.size == rows * meta["top"] * 8, (rw.shape, rows, gen.shape, top.size)
assert tok.size == sum(d["tokens"] for d in docs)
tok.tofile(f"{OUT}/tokens.i32"); top.tofile(f"{OUT}/top.bin"); rw.astype(np.float32).tofile(f"{OUT}/rows.f32")
gen.tofile(f"{OUT}/gen.u8")
meta.update({"corpus": "diag186: subsets of the parents named in docs[].parent (see docs[].pidx)", "corpus_fnv1a64": None,
             "rows": rows, "docs": docs, "created": "2026-11-14"})
json.dump(meta, open(f"{OUT}/kld.json", "w"))
print("docs", len(docs), "rows", rows, "tokens", int(tok.size), "gen rows before mask", int(gen.sum()))

# -- gen mask: intersect with the parents' masks and the challenge rule (genmask181 make writes in place, reads first)
subprocess.run([sys.executable, "-I", GM, "make", OUT, f"{OUT}/gen.u8", TOK], check=True)
g2 = np.fromfile(f"{OUT}/gen.u8", np.uint8)
print("gen rows after genmask", int(g2.sum()), "of", rows)
