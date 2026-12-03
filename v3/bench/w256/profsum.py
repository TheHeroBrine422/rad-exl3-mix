#!/usr/bin/env python3
"""profsum.py LOG [LOG2] -- the last `per-op timing` table of a radiance --profile-ops server log: per op kind and per exl3i_dense shape
(N, K, act; rates pooled): calls, total ms, us/call, share of the table's total; with LOG2 the second column set and the ratio."""
import re, sys
from collections import defaultdict
def table(p):
    L = open(p, errors="replace").read().splitlines()
    st = [i for i, l in enumerate(L) if l.startswith("per-op timing")][-1]
    kind, shape = defaultdict(lambda: [0, 0.0]), defaultdict(lambda: [0, 0.0])
    for l in L[st:]:
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\w+)\s+(\S+)\s+([\d.]+|-)\s+(\S+)\s*(.*)", l)
        if not m: continue
        calls, tot, op, geo = int(m[1]), float(m[2]), m[7], m[8]
        kind[op][0] += calls; kind[op][1] += tot
        if op == "exl3i_dense":
            g = re.sub(r"rate=[\d.]+\s*", "", geo); g = re.sub(r"\s*#\d+\s+\S+\s*$", "", g)
            shape[g][0] += calls; shape[g][1] += tot
    return kind, shape
A = table(sys.argv[1]); B = table(sys.argv[2]) if len(sys.argv) > 2 else None
for i, title in ((0, "by op kind"), (1, "exl3i_dense by shape")):
    ta = sum(v[1] for v in A[i].values()) if i == 0 else sum(v[1] for v in A[0].values())
    print(f"{title} (calls, total ms, us/call, share)" + (" | LOG2 ... | ratio us/call" if B else ""))
    for k, v in sorted(A[i].items(), key=lambda kv: -kv[1][1])[:24]:
        s = f"  {k[:92]:92s} {v[0]:7d} {v[1]:9.1f} {1e3 * v[1] / v[0]:8.1f} {100 * v[1] / ta:5.1f}%"
        if B:
            w = B[i].get(k, [0, 0.0])
            s += f" | {w[0]:7d} {w[1]:9.1f} {1e3 * w[1] / w[0] if w[0] else 0:8.1f} | x{(w[1] / w[0]) / (v[1] / v[0]) if w[0] else 0:.3f}"
        print(s)
print(f"total ms {sum(v[1] for v in A[0].values()):.1f}" + (f" | {sum(v[1] for v in B[0].values()):.1f}" if B else ""))
