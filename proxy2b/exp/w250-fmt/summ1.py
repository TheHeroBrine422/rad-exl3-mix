#!/usr/bin/env python3
"""summ1.py DIR GOLDEN -- phase-1 table: held-out gold KLD of every arm, paired per-document bootstrap vs scales-only QAD (arm 0) at
the same K and vs the equal-bytes control, overfit gap, bytes. DIR = pulled phase1/ (TAG/{result.json, score.f32, train.jsonl}).
Writes DIR/summary1.md and summary1.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

D, G = sys.argv[1:3]

from pcmp_lite import pcmp

def R(tag):
    f = f"{D}/{tag}/result.json"
    return json.load(open(f)) if os.path.exists(f) else None

NAMES = {"a0": "0 scales only", "a0s1": "0 scales only, seed 1 (noise)", "a1": "1 + LUT 256", "a2": "2 + monotone map 16", "a3": "3 + group scales (0.0625 bpw)",
         "a4": "4 + low-rank r16", "a5": "5 + zero-point", "a5b": "5b + per-output bias", "c3": "ctl3: scales only, +0.0625 bpw to K", "c4": "ctl4: scales only, + low-rank bpw to K"}
CTL = {"a3": "c3", "a4": "c4"}
out = {}; lines = []
def slope(K, bpw):
    """d ln KLD / d bpw of scales-only QAD, from the controls (c3: +0.0625 bpw, c4: + low-rank bpw) vs arm 0: log-linear, local to the arm's bytes"""
    a0 = R(f"p1-K{K}-a0"); cs = []
    for c in ("c3", "c4"):
        r = R(f"p1-K{K}-{c}"); m = f"{D}/p1-K{K}-{c}/result.json"
        if a0 and r:
            xb = {"c3": 0.0625, "c4": 0.3292}[c]; cs.append((xb, np.log(r["gold_kld"] / a0["gold_kld"])))
    if not cs: return None
    cs.sort(); (x1, y1) = cs[0]
    if bpw <= x1 or len(cs) == 1: return y1 / x1
    (x2, y2) = cs[1]; return (y2 - y1) / (x2 - x1) if bpw > x1 else y1 / x1
for K in ("2.5", "4"):
    base = R(f"p1-K{K}-a0")
    if not base: continue
    lines.append(f"\n### K = {K}\n\n| arm | extra bpw | held-out gold KLD | vs arm 0 (ratio [95 % CI]) | vs equal-bytes baseline (ratio [95 % CI]) | byte-adjusted ratio vs arm 0 (slope interpolation) | held-out stop KL / last train KL | steps |\n|---|---|---|---|---|---|---|---|")
    for tag in ("a0", "a0s1", "a1", "a2", "a3", "a4", "a5", "a5b", "c3", "c4", "a6x", "a6y"):
        r = R(f"p1-K{K}-{tag}")
        if not r: continue
        sc = f"{D}/p1-K{K}-{tag}/score.f32"; b0 = f"{D}/p1-K{K}-a0/score.f32"
        v0 = pcmp(G, b0, sc) if tag != "a0" and os.path.exists(sc) else None
        cname = CTL.get(tag); vc = None
        if cname and R(f"p1-K{K}-{cname}"): vc = pcmp(G, f"{D}/p1-K{K}-{cname}/score.f32", sc)
        eq = vc or v0
        out[f"K{K}-{tag}"] = {"extra_bpw": r.get("extra_bpw", 0), "gold_kld": r["gold_kld"], "vs_a0": v0, "vs_equal_bytes": eq, "held_best": r["held_best"],
                             "train_kl_last": r["train_kl_last"], "steps": r["steps"]}
        sl = slope(K, r.get('extra_bpw', 0)); adj = None if (sl is None or v0 is None) else v0['ratio'] / float(np.exp(sl * r.get('extra_bpw', 0)))
        out[f'K{K}-{tag}']['byte_adjusted_ratio'] = adj
        fm = lambda v: "-" if v is None else f"{v['ratio']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}]"
        lines.append(f"| {NAMES.get(tag, tag)} | {r.get('extra_bpw', 0):.4f} | {r['gold_kld']:.5f} | {fm(v0)} | {fm(eq) if tag in ('a1','a2','a3','a4','a5','a5b','a6x','a6y') else '-'} | {'-' if adj is None or tag in ('c3','c4','a0','a0s1') else '%.4f' % adj} | {r['held_best']:.5f} / {r['train_kl_last']:.5f} | {r['steps']} |")
json.dump(out, open(f"{D}/summary1.json", "w"), indent=1)
open(f"{D}/summary1.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
