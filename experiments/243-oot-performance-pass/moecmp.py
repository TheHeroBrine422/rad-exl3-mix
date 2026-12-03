#!/usr/bin/env python3
"""moecmp.py TAG BASE VAR -- w256: test_moe --bench outputs (data/w256/bench/TAG-NAME-MODE-rR.txt, rounds pooled: median of the
rounds) per mode, section and M: the gate_up + down pair (unchained ch0 / chained ch1, us) of BASE and VAR and VAR / BASE; per mode the
geometric mean of the ratios and the worst."""
import glob, math, os, re, statistics as st, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data/w256/bench")
tag, A, B = sys.argv[1:4]
def load(n, mode):
    rows = {}
    for f in sorted(glob.glob(f"{D}/{tag}-{n}-{mode}-r*.txt")):
        sec = None
        for l in open(f):
            if "|" in l and not l.strip().startswith("M") and not re.match(r"\s*\d", l): sec = l.split("|")[0].strip()
            m = re.match(r"\s*(\d+)\s+(\d+)\s+(\d+)\s+\|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+\|\s+(\S+)\s+(\S+)\s+(\S+)", l)
            if m and sec:
                rows.setdefault((sec, int(m[1]), "ch0"), []).append(float(m[6]))
                if m[10] != "n/a": rows.setdefault((sec, int(m[1]), "ch1"), []).append(float(m[10]))
    return {k: st.median(v) for k, v in rows.items()}
for mode in ("auto", "f16", "dot", "i8"):
    a, b = load(A, mode), load(B, mode)
    rs = [(k, b[k] / a[k]) for k in a if k in b]
    if not rs: continue
    gm = math.exp(sum(math.log(r) for _, r in rs) / len(rs))
    worst = max(rs, key=lambda x: x[1]); best = min(rs, key=lambda x: x[1])
    print(f"{mode:5s} cells {len(rs):3d}  geomean {B}/{A} x{gm:.4f}  worst x{worst[1]:.3f} {worst[0]}  best x{best[1]:.3f} {best[0]}")
