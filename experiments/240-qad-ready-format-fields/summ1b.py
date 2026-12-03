#!/usr/bin/env python3
"""summ1b.py DIR GOLDEN2B -- the 2B rerun table (K2.5): arm 0 vs the top-two arms, paired bootstrap on the golden."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pcmp_lite import pcmp
D, G = sys.argv[1:3]
R = lambda t: json.load(open(f"{D}/{t}/result.json")) if os.path.exists(f"{D}/{t}/result.json") else None
lines = ["| arm (2B, K2.5) | extra bpw | held-out gold KLD | vs arm 0 (ratio [95 % CI]) | early-stop-slice KL / last train KL | steps |", "|---|---|---|---|---|---|"]
out = {}
for t, n in (("p2b-a0", "0 scales only"), ("p2b-a0s1", "0 scales only, seed 1 (noise)"), ("p2b-a5b", "5b + per-output bias (lr x3)"), ("p2b-a5b-lr1", "5b + per-output bias (lr x1)"), ("p2b-a5b-lr0.33", "5b + per-output bias (lr x0.33)"), ("p2b-a5", "5 + zero-point (lr x1)"), ("p2b-a5-lr0.33", "5 + zero-point (lr x0.33)"), ("p2b-a6x", "6 bias + zero-point"), ("p2b-c3", "ctl3: +0.0625 bpw to K")):
    r = R(t)
    if not r: continue
    v = pcmp(G, f"{D}/p2b-a0/score.f32", f"{D}/{t}/score.f32") if t != "p2b-a0" else None
    out[t] = {"result": r, "vs_a0": v}
    f = "-" if v is None else f"{v['ratio']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}]"
    lines.append(f"| {n} | {r['extra_bpw']:.4f} | {r['gold_kld']:.5f} | {f} | {r['held_best']:.5f} / {r['train_kl_last']:.5f} | {r['steps']} |")
json.dump(out, open(f"{D}/summary1b.json", "w"), indent=1); open(f"{D}/summary1b.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
