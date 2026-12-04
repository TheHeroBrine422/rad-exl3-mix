#!/usr/bin/env python3
"""i8xsum.py [BUILD] -- w271: i8x.sh's outputs (data/w271/bench/i8x{on,off}-k<K>-BUILD-rR.txt): one row a rate, INT8 VERIFY on / off of the
48 : 16 layer mean (median over the rounds) at each row count, then the off layer's us and the tile-band means (17..32, 33..48, 49..64,
65..128 rows) that the per-rate start row is read from. M 16 is the decode form either way: a control."""
import glob, os, re, statistics as st, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/w271/bench"); b = sys.argv[1] if len(sys.argv) > 1 else "h2"
def load(tag):
    lay = {}
    for f in sorted(glob.glob(f"{D}/{tag}-{b}-r*.txt")):
        for l in open(f):
            m = re.match(r"layer M\s+(\d+) (\S+)\s*: .* mean \(48 GDN : 16 attention\)\s+([\d.]+)", l)
            if m: lay.setdefault(int(m[1]), []).append(float(m[3]))
    return {k: st.median(v) for k, v in lay.items()}
Ks = sorted({re.search(r"-k([\d.]+)-", f)[1] for f in glob.glob(f"{D}/i8xon-k*-{b}-r*.txt")}, key=float)
rows = None; R = {}
for k in Ks:
    off, on = load(f"i8xoff-k{k}"), load(f"i8xon-k{k}")
    rows = sorted(set(off) & set(on)); R[k] = (off, on)
print("| K | " + " | ".join(str(r) for r in rows) + " |\n|---|" + "---|" * len(rows))
for k in Ks:
    off, on = R[k]; print(f"| {k} | " + " | ".join(f"{on[r] / off[r]:.3f}" for r in rows) + " |")
print("\n| K | off layer us at 17 / 33 / 49 / 65 rows | on / off mean, 17..32 | 33..48 | 49..64 | 65..128 |\n|---|---|---|---|---|---|")
band = lambda off, on, lo, hi: st.mean(on[r] / off[r] for r in rows if lo <= r <= hi)
for k in Ks:
    off, on = R[k]
    print(f"| {k} | {off[17]:.0f} / {off[33]:.0f} / {off[49]:.0f} / {off[65]:.0f} | {band(off, on, 17, 32):.3f} | {band(off, on, 33, 48):.3f} | {band(off, on, 49, 64):.3f} | {band(off, on, 65, 128):.3f} |")
