#!/usr/bin/env python3
"""cmp247.py A/train.jsonl B/train.jsonl [FROM TO] -- w247: train_kl of the shared "main" steps of two runs: bit-equal count, the first
differing step, max relative drift. For a resumed run the last record of a step wins (the resume's)."""
import json, sys


def load(p):
    out = {}
    for l in open(p):
        r = json.loads(l)
        if r.get("what") == "main": out[r["step"]] = r["train_kl"]
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
lo, hi = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 10 ** 9)
sh = sorted(k for k in a if k in b and lo < k <= hi)
eq = [k for k in sh if a[k] == b[k]]
ne = [k for k in sh if a[k] != b[k]]
rel = max((abs(a[k] - b[k]) / abs(b[k]) for k in sh), default=0.0)
print(json.dumps({"shared": len(sh), "range": [sh[0], sh[-1]] if sh else None, "bit_equal": len(eq), "first_diff": ne[0] if ne else None,
                  "first_diff_values": [a[ne[0]], b[ne[0]]] if ne else None, "max_rel_drift": rel}))
