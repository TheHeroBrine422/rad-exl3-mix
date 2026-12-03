#!/usr/bin/env python3
"""profcmp.py OURS.serve.log OOT.serve.log -- last `per-op timing` table of two --profile-ops server logs (same file, same request mix), rows matched by
(op, geometry, tensor); per op kind: calls, total ms, us/call for both and the difference. Prints the largest differences and the by-op-kind sums."""
import re, sys
from collections import defaultdict
def table(p):
    L = open(p, errors="replace").read().splitlines()
    st = [i for i, l in enumerate(L) if l.startswith("per-op timing")][-1]
    rows = {}; byop = defaultdict(lambda: [0, 0.0])
    for l in L[st:]:
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\w+)\s+(\S+)\s+([\d.]+|-)\s+(\S+)\s*(.*)", l)
        if not m: continue
        calls, tot, us, site, join, wait, op, geo = int(m[1]), float(m[2]), float(m[3]), m[4], m[5], m[6], m[7], m[8]
        key = (op, re.sub(r"\s*#\d+\s+\S+\s*$", "", re.sub(r"rate=[\d.]+\s*", "", geo)))
        rows[key] = rows.get(key, (0, 0.0)); rows[key] = (rows[key][0] + calls, rows[key][1] + tot)
        byop[op][0] += calls; byop[op][1] += tot
    return rows, byop
(a, ao), (b, bo) = table(sys.argv[1]), table(sys.argv[2])
print("by op kind (calls, total ms, us/call):  ours | oot | oot-ours us/call")
for op in sorted(set(ao) | set(bo), key=lambda o: -(ao.get(o, [0, 0])[1] + bo.get(o, [0, 0])[1])):
    x, y = ao.get(op, [0, 0.0]), bo.get(op, [0, 0.0])
    ux, uy = (1e3 * x[1] / x[0] if x[0] else 0), (1e3 * y[1] / y[0] if y[0] else 0)
    print(f"  {op:34s} {x[0]:7d} {x[1]:10.1f} {ux:8.1f} | {y[0]:7d} {y[1]:10.1f} {uy:8.1f} | {uy - ux:+8.1f}")
print("\nexl3i_dense by shape (us/call ours | oot | ratio), the largest oot-ours total first:")
sh = [(k, a.get(k, (0, 0.0)), b.get(k, (0, 0.0))) for k in set(a) | set(b) if k[0] == "exl3i_dense"]
for k, x, y in sorted(sh, key=lambda t: -(t[2][1] - t[1][1]))[:14]:
    ux, uy = (1e3 * x[1] / x[0] if x[0] else 0), (1e3 * y[1] / y[0] if y[0] else 0)
    print(f"  {x[0]:6d} {k[1][:96]:96s} {ux:7.1f} | {uy:7.1f}  x{uy / ux if ux else 0:.2f}")
print("total ms ours %.1f oot %.1f" % (sum(v[1] for v in ao.values()), sum(v[1] for v in bo.values())))
