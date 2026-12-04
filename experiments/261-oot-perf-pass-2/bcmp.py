#!/usr/bin/env python3
"""bcmp.py TAG BASE VAR [VAR2...] -- bench_twopass outputs (data/w256/bench/TAG-NAME-rR.txt, rounds pooled: median of the per-round medians;
a name OTHERTAG:NAME reads another tag's files)
per (shape, M): us of each build and the ratio VAR / BASE; y digests marked = (same bits as BASE) or * (differ). Layer means last."""
import glob, re, statistics as st, sys, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/w261", os.environ.get("BENCH", "bench"))   # BENCH=bench-dad1: dad1's outputs
tag, names = sys.argv[1], sys.argv[2:]
def load(n):
    rows, lay = {}, {}
    t, n = n.split(":") if ":" in n else (tag, n)
    for f in sorted(glob.glob(f"{D}/{t}-{n}-r*.txt")):
        for l in open(f):
            m = re.match(r"(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+y (\w+)", l)
            if m: rows.setdefault((m[1], int(m[4]), m[5]), []).append((float(m[6]), m[9]))
            m = re.match(r"layer M\s+(\d+) (\S+)\s*: .* mean \(48 GDN : 16 attention\)\s+([\d.]+)", l)
            if m: lay.setdefault((int(m[1]), m[2]), []).append(float(m[3]))
    return rows, lay
R = [load(n) for n in names]
print(f"{'shape':8s} {'M':>4s} {'mode':5s} " + " ".join(f"{n:>16s}" for n in names))
for k in R[0][0]:
    b = st.median(v[0] for v in R[0][0][k]); dg = R[0][0][k][0][1]
    cells = [f"{b:10.1f}      "]
    for r in R[1:]:
        if k not in r[0]: cells.append(f"{'-':>16s}"); continue
        v = st.median(x[0] for x in r[0][k]); same = "=" if r[0][k][0][1] == dg else "*"
        cells.append(f"{v:8.1f} x{v / b:.3f}{same}")
    print(f"{k[0]:8s} {k[1]:4d} {k[2]:5s} " + " ".join(cells))
for k in R[0][1]:
    b = st.median(R[0][1][k])
    print(f"layer M {k[0]:4d} {k[1]:4s} " + f"{b:10.1f}       " + " ".join(f"{st.median(r[1][k]):8.1f} x{st.median(r[1][k]) / b:.3f} " if k in r[1] else "-" for r in R[1:]))
