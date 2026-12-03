#!/usr/bin/env python3
"""mixk.py OUT LO_WQ HI_WQ FRAC [--k-lo K --k-hi K] -- a mixed-K wq dir (symlinks): a FRAC share of the trunk weights (by count,
error diffusion over the tensors in key order) from HI_WQ, the rest from LO_WQ. Prints the realised share and mean K.
(equal-bytes controls: arm 3 = K + 0.0625 bpw, arm 4 = K + its low-rank bpw, built from uniform quants at K and K + step)"""
import os, sys
from safetensors import safe_open
out, lo, hi, frac = sys.argv[1:5]; frac = float(frac)
k_lo = float(sys.argv[sys.argv.index("--k-lo") + 1]) if "--k-lo" in sys.argv else 0.0
k_hi = float(sys.argv[sys.argv.index("--k-hi") + 1]) if "--k-hi" in sys.argv else 0.0
os.makedirs(out, exist_ok=True)
fs = sorted(f for f in os.listdir(lo) if f.endswith(".safetensors"))
def n_el(f):
    with safe_open(os.path.join(lo, f), "pt") as h: return h.get_slice("weight").get_shape()
seen = hi_w = 0
for f in fs:
    s = n_el(f); n = s[0] * s[1]
    use_hi = hi_w < frac * (seen + n / 2)
    src = os.path.abspath(os.path.join(hi if use_hi else lo, f)); dst = os.path.join(out, f)
    if os.path.lexists(dst): os.remove(dst)
    os.symlink(src, dst)
    seen += n; hi_w += n if use_hi else 0
print(f"{len(fs)} tensors, hi share {hi_w / seen:.4f} (target {frac}); mean K {k_lo + (k_hi - k_lo) * hi_w / seen:.4f}")
