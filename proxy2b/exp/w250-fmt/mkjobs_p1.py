#!/usr/bin/env python3
"""mkjobs_p1.py -- phase-1 job lines (TAG<TAB>cmd): every arm at K = 2.5 and 4 on the uniform base, plus the equal-bytes controls
(arm 0 on a mixed-K base with the extra bits given to K). Usage: mkjobs_p1.py [K ...]"""
import sys
E = "/data/q27/w250/stage/code/proxy2b/exp/w250-fmt"; Q = "/data/q27/w250/q"
HI = {"2.5": ("2.625", "3.0"), "4": ("4.125", "4.5")}        # c3: + 0.0625 bpw (half the weights at K + 1/8); c4: low-rank bpw (hi = K + 1/2)
LR_BPW = 0.3292
Ks = sys.argv[1:] or ["2.5", "4"]
def wait(*ks): return " ".join(f"while [ ! -f {Q}/K{k}/wq/.done ]; do sleep 20; done;" for k in ks)
arms = [("a0", "-", ""), ("a0s1", "-", "--seed 1"), ("a1", "lut", ""), ("a2", "mono", ""), ("a3", "gs", ""), ("a4", "lr", ""),
        ("a5", "zp", ""), ("a5b", "bias", "")]
for K in Ks:
    base = f"{Q}/K{K}/wq"
    for tag, arm, extra in arms:
        print(f"p1-K{K}-{tag}\t{wait(K)} python {E}/run_arm.py p1-K{K}-{tag} --wq {base} --arm {arm} {extra}")
    h3, h4 = HI[K]
    print(f"mix-K{K}-c3\t{wait(K, h3)} python {E}/mixk.py {Q}/mix-K{K}-c3 {base} {Q}/K{h3}/wq 0.5 --k-lo {K} --k-hi {h3} > {Q}/mix-K{K}-c3.txt")
    print(f"mix-K{K}-c4\t{wait(K, h4)} python {E}/mixk.py {Q}/mix-K{K}-c4 {base} {Q}/K{h4}/wq {LR_BPW / (float(h4) - float(K)):.4f} --k-lo {K} --k-hi {h4} > {Q}/mix-K{K}-c4.txt")
    for c in ("c3", "c4"):
        print(f"p1-K{K}-{c}\twhile [ ! -f {Q}/mix-K{K}-{c}.txt ]; do sleep 20; done; python {E}/run_arm.py p1-K{K}-{c} --wq {Q}/mix-K{K}-{c} --arm -")
