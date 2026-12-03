#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""eqcheck186.py ROWS_A ROWS_B [N_ROWS] -- #186 equivalence bar: two radiance rows files (4 float32 per position: KL,
candidate NLL, reference NLL, top-1 agreement) for the same arm and golden, e.g. box2 (-b2) vs ds8. Prints the max
per-row absolute difference in each column (column 0 = KL is the one that matters for the score), how many rows differ by
more than 1e-5, and whether the files are byte-identical. Pass when max |dKL| <= 1e-5."""
import sys

import numpy as np

a_path, b_path = sys.argv[1], sys.argv[2]
a_raw, b_raw = open(a_path, "rb").read(), open(b_path, "rb").read()
print("byte-identical:", a_raw == b_raw, "| sizes", len(a_raw), len(b_raw))
a = np.frombuffer(a_raw, np.float32).reshape(-1, 4).astype(np.float64)
b = np.frombuffer(b_raw, np.float32).reshape(-1, 4).astype(np.float64)
assert a.shape == b.shape, (a.shape, b.shape)
d = np.abs(a - b)
for c, name in enumerate(["KL", "cand NLL", "ref NLL", "top1"]):
    print(f"col {c} ({name}): max |d| {d[:, c].max():.3g}  rows with |d| > 1e-5: {int((d[:, c] > 1e-5).sum())} of {a.shape[0]}")
print(f"max per-row |dKL| = {d[:, 0].max():.3g} (row {int(d[:, 0].argmax())}); mean KL {a[:, 0].mean():.6f} vs {b[:, 0].mean():.6f}")
print("PASS (<= 1e-5)" if d[:, 0].max() <= 1e-5 else "FAIL (> 1e-5)")
