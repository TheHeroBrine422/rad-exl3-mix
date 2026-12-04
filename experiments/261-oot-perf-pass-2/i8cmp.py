#!/usr/bin/env python3
"""i8cmp.py [BUILD] -- w261: i8bench.sh's outputs (data/w261/bench/i8{on,off}-k<K>-BUILD-rR.txt): per K and rows the 48 : 16 layer mean (us,
median of the rounds) with INT8 VERIFY off / on and on / off, the same for gate_up and down, and per K the smallest row count from which
on / off stays below 1 (the crossover). M 16 is the decode form either way (the switch starts at 17 rows): a control."""
import glob, os, re, statistics as st, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/w261/bench"); b = sys.argv[1] if len(sys.argv) > 1 else "head"
def load(tag):
    lay, sh = {}, {}
    for f in sorted(glob.glob(f"{D}/{tag}-{b}-r*.txt")):
        for l in open(f):
            m = re.match(r"layer M\s+(\d+) (\S+)\s*: .* mean \(48 GDN : 16 attention\)\s+([\d.]+)", l)
            if m: lay.setdefault(int(m[1]), []).append(float(m[3]))
            m = re.match(r"(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s+([\d.]+)", l)
            if m and m[1] in ("gate_up", "down"): sh.setdefault((m[1], int(m[4])), []).append(float(m[6]))
    return {k: st.median(v) for k, v in lay.items()}, {k: st.median(v) for k, v in sh.items()}
print("| K | rows | layer off us | layer on us | on / off | gate_up on / off | down on / off |\n|---|---|---|---|---|---|---|")
cross = {}
for k in (2, 3, 4, 5, 6):
    off, soff = load(f"i8off-k{k}"); on, son = load(f"i8on-k{k}")
    rs = sorted(set(off) & set(on)); ok = None
    for r in rs:
        q = on[r] / off[r]
        print(f"| {k} | {r} | {off[r]:.1f} | {on[r]:.1f} | {q:.3f} | {son[('gate_up', r)] / soff[('gate_up', r)]:.3f} | {son[('down', r)] / soff[('down', r)]:.3f} |")
    for r in rs[::-1]:
        if r > 16 and on[r] / off[r] < 1: ok = r
        elif r > 16: break
    cross[k] = ok
print("\ncrossover (smallest measured row count from which on / off < 1 at every larger one):", cross)
