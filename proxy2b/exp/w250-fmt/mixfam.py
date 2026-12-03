#!/usr/bin/env python3
"""mixfam.py OUT MLP_WQ OTHER_WQ -- the w06 'family' mix as a wq dir of symlinks: MLP tensors (gate / up / down) from MLP_WQ, the
attention / GDN tensors from OTHER_WQ (K2 / K3 -> 2.47 bpw). Prints the share of weights from MLP_WQ."""
import os, sys
from safetensors import safe_open
out, mlp, other = sys.argv[1:4]; os.makedirs(out, exist_ok=True); tot = nm = 0
for f in sorted(x for x in os.listdir(mlp) if x.endswith(".safetensors")):
    is_mlp = ".mlp." in f
    with safe_open(os.path.join(mlp, f), "pt") as h: s = h.get_slice("weight").get_shape()
    tot += s[0] * s[1]; nm += s[0] * s[1] if is_mlp else 0
    d = os.path.join(out, f)
    if os.path.lexists(d): os.remove(d)
    os.symlink(os.path.abspath(os.path.join(mlp if is_mlp else other, f)), d)
print(f"MLP share {nm / tot:.4f}")
