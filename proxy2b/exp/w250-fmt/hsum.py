#!/usr/bin/env python3
"""hsum.py OUT SHARD_DIR... -- sum hcollect.py shards (same names; hessian_upper f32 packed, rows in the metadata) into OUT (fp64 sum,
written .part then renamed)."""
import os, sys, json
import torch
from safetensors import safe_open
from safetensors.torch import save_file
out, shards = sys.argv[1], sys.argv[2:]; dst = out.rstrip("/") + ".part"; os.makedirs(dst, exist_ok=True)
names = sorted(f for f in os.listdir(shards[0]) if f.endswith(".safetensors"))
for n in names:
    acc = None; rows = 0; meta = None
    for s in shards:
        with safe_open(f"{s}/{n}", "pt") as h:
            t = h.get_tensor("hessian_upper").double(); m = h.metadata()
        acc = t if acc is None else acc + t; rows += int(m["rows"]); meta = meta or m
    meta = dict(meta); meta["rows"] = str(rows); meta["shards"] = str(len(shards))
    save_file({"hessian_upper": acc.float().contiguous()}, f"{dst}/{n}", metadata=meta)
os.rename(dst, out); print("HSUM DONE", len(names), "files,", rows, "rows")
