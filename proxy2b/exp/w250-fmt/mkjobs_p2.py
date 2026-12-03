#!/usr/bin/env python3
"""mkjobs_p2.py [p123|p456|p1k] -- phase-2 job lines. The tensor choice is a fixed rule (README): depth bands 0-7 / 8-15 / 16-23, band middle lo + 4, per type the
layer of that type nearest the middle (tie: lower); a second tensor (MLP down, GDN out_proj) = the next layer of that type.
p123: per X one chain  P2 (X bf16 trainable) -> requant (student Hessian, mad K2.5) -> heal (128 steps)
p456: per type, mid-depth X only:  P4 (MXFP4 STE) -> P5 (requant mad K2.5) -> P6 (HEPH K3)
p1k:  P1 at the matching K for P4 / P6: base with X from the uniform K4 / K3 quant, full arm-0 heal"""
import sys
E = "/data/q27/w250/stage/code/proxy2b/exp/w250-fmt"; Q = "/data/q27/w250/q"; L = "model.language_model.layers"
BASE = f"{Q}/K2.5/wq"
def types():
    full = [l for l in range(24) if l % 4 == 3]; gdn = [l for l in range(24) if l % 4 != 3]; allm = list(range(24))
    return [("mlp_gate", "mlp.gate_proj", allm, 1), ("mlp_down", "mlp.down_proj", allm, 2), ("attn_q", "self_attn.q_proj", full, 1),
            ("attn_o", "self_attn.o_proj", full, 1), ("gdn_qkv", "linear_attn.in_proj_qkv", gdn, 1), ("gdn_out", "linear_attn.out_proj", gdn, 2)]
def pick():
    out = []
    for name, suf, layers, n in types():
        for bi, lo in enumerate((0, 8, 16)):
            mid = lo + 4
            first = min(layers, key=lambda l: (abs(l - mid), l)); sel = [first]
            if n == 2: sel.append(min(l for l in layers if l > first))
            for j, l in enumerate(sel): out.append((f"L{l}-{name}", f"{L}.{l}.{suf}", name, bi, j))
    return out
T = pick()
mode = sys.argv[1] if len(sys.argv) > 1 else None
if mode == "p123":
    for tid, key, name, bi, j in T:
        A = f"--wq {BASE} --key {key}"
        print(f"p2-{tid}\tpython {E}/p2.py train P2-{tid} {A} && python {E}/p2.py requant P3rq-{tid} {A} --from P2-{tid} --K 2.5 && "
              f"python {E}/p2.py heal P3-{tid} {A} --from P2-{tid} --wqx /data/q27/w250/phase2/P3rq-{tid}/q/wq --max-steps 128")
elif mode == "p456":
    for tid, key, name, bi, j in T:
        if bi != 1 or j != 0: continue
        A = f"--wq {BASE} --key {key} --mode mxfp4 --x-scales 0"
        print(f"p4-{tid}\tpython {E}/p2.py train --lrmult D=16 P4-{tid} {A} && python {E}/p2.py requant P5rq-{tid} {A} --from P4-{tid} --K 2.5 && "
              f"python {E}/p2.py heal P5-{tid} --wq {BASE} --key {key} --from P4-{tid} --wqx /data/q27/w250/phase2/P5rq-{tid}/q/wq --max-steps 128 && "
              f"python {E}/p2.py requant P6rq-{tid} {A} --from P4-{tid} --K 3 --codebook heph && "
              f"python {E}/p2.py heal P6-{tid} --wq {BASE} --key {key} --from P4-{tid} --wqx /data/q27/w250/phase2/P6rq-{tid}/q/wq --max-steps 128")
elif mode == "p1k":
    for tid, key, name, bi, j in T:
        if bi != 1 or j != 0: continue
        for k in ("4", "3"):
            print(f"p1k{k}-{tid}\tpython {E}/p2.py swapk P1k{k}-{tid} --wq {BASE} --key {key} --wqx {Q}/K{k}/wq")
