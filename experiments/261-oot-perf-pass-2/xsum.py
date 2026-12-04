#!/usr/bin/env python3
"""xsum.py -- w261: xbench.sh's outputs (data/w261/bench/x<test>-<model>-k<K>-xm-rR.txt) as three tables per model and rate:
threshold (the A8 row / the f16 row per row count: where A8 starts to pay), INT8 VERIFY on / off, and the K split (forced n / the shipped
rule; pin 1 = unsplit). The time is the sum over the model's timed shapes (q27: the 48 : 16 layer mean), median of the rounds."""
import glob, os, re, statistics as st
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/w261/bench")
def load(tag):
    T = {}
    for f in sorted(glob.glob(f"{D}/{tag}-xm-r*.txt")):
        for l in open(f):
            m = re.match(r"sum\s+M\s+(\d+)\s+(\S+)\s*:\s+([\d.]+) us", l) or re.match(r"layer M\s+(\d+) (\S+)\s*: .* mean \(48 GDN : 16 attention\)\s+([\d.]+)", l)
            if m: T.setdefault((int(m[1]), m[2].rstrip(":")), []).append(float(m[3]))
    return {k: st.median(v) for k, v in T.items()}
for mdl in ("q27", "q9", "g12", "g4", "g31"):
    for k in (3, 5):
        thr = load(f"xthr-{mdl}-k{k}")
        if not thr: continue
        Ms = sorted(set(M for M, _ in thr))
        print(f"\n### {mdl} K{k}")
        print("A8 row / f16 row by rows: " + "  ".join(f"{M}: {thr[(M,'a8')] / thr[(M,'f16')]:.2f}" for M in Ms if (M, 'a8') in thr and (M, 'f16') in thr))
        print("   f16 row us: " + "  ".join(f"{M}: {thr[(M,'f16')]:.0f}" for M in Ms if (M, 'f16') in thr))
        on, off = load(f"xi8on-{mdl}-k{k}"), load(f"xi8off-{mdl}-k{k}")
        if on and off: print("INT8 VERIFY on / off (a8 row): " + "  ".join(f"{M}: {on[(M,'a8')] / off[(M,'a8')]:.2f}" for M in sorted(set(M for M, _ in on)) if (M, 'a8') in off))
        ks = {n: load(f"xks{n}-{mdl}-k{k}") for n in (1, 0, 4, 8, 16)}
        if ks[0]:
            for mode in ("f16", "a8"):
                rows = []
                for M in sorted(set(M for M, md in ks[0] if md == mode)):
                    base = ks[0][(M, mode)]
                    rows.append(f"{M}: " + " ".join(f"n{n} {ks[n][(M, mode)] / base:.2f}" for n in (1, 4, 8, 16) if (M, mode) in ks[n]))
                print(f"K split forced / shipped ({mode} row): " + " | ".join(rows))
