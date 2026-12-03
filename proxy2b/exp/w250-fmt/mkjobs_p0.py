#!/usr/bin/env python3
"""mkjobs_p0.py -- phase-0 job lines: NariQ gradients + measured swaps at K2.5, K4 and the family mix (MLP K2, rest K3)."""
E = "/data/q27/w250/stage/code/proxy2b/exp/w250-fmt"; Q = "/data/q27/w250/q"
LAD = "2 2.5 2.625 3 3.5 4 4.125 4.5 5 6".split()
def wait(*ks): return " ".join(f"while [ ! -f {Q}/K{k}/wq/.done ]; do sleep 20; done;" for k in ks)
ladder = ",".join(f"{k}={Q}/K{k}/wq" for k in LAD)
print(f"mix-fam\t{wait('2', '3')} python {E}/mixfam.py {Q}/mix-fam {Q}/K2/wq {Q}/K3/wq > {Q}/mix-fam.txt")
asg = {"K25": f"{Q}/K2.5/wq", "K4": f"{Q}/K4/wq", "mixF": f"{Q}/mix-fam"}
for tag, wq in asg.items():
    w = wait(*LAD) + (f" while [ ! -f {Q}/mix-fam.txt ]; do sleep 20; done;" if tag == "mixF" else "")
    print(f"p0-grad-{tag}\t{w} python {E}/phase0.py grad {tag} --wq {wq} --ladder {ladder} --nwin 256")
for tag, wq in asg.items():
    w = wait(*LAD) + (f" while [ ! -f {Q}/mix-fam.txt ]; do sleep 20; done;" if tag == "mixF" else "")
    for i in range(4):
        print(f"p0-swap-{tag}-bf16-{i}\t{w} python {E}/phase0.py swap {tag} --wq {wq} --to bf16 --stride 1 --shard {i}/4")
for i in range(4):
    print(f"p0-swap-K25-K3.5-{i}\t{wait('2.5', '3.5')} python {E}/phase0.py swap K25 --wq {Q}/K2.5/wq --to {Q}/K3.5/wq --stride 1 --shard {i}/4")
