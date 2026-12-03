#!/usr/bin/env python3
"""summ1.py DIR GOLDEN -- phase-1 table: held-out gold KLD of every arm, paired per-document bootstrap vs scales-only QAD (arm 0) at
the same K and vs the equal-bytes control, overfit gap, bytes. DIR = pulled phase1/ (TAG/{result.json, score.f32, train.jsonl}).
Writes DIR/summary1.md and summary1.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

D, G = sys.argv[1:3]

def pcmp(a, b, boot=2000):
    m = json.load(open(f"{G}/kld.json"))
    A = np.fromfile(a, np.float32).reshape(-1, 4); B = np.fromfile(b, np.float32).reshape(-1, 4)
    gen = A[:, 2] > 0; sa, sb, n = [], [], []
    for d in m["docs"]:
        k = d["tokens"] - 1 - d["score_from"]; s = slice(d["row0"], d["row0"] + k); gg = gen[s]
        sa.append(A[s, 0][gg].sum()); sb.append(B[s, 0][gg].sum()); n.append(gg.sum())
    sa, sb, n = map(np.asarray, (sa, sb, n))
    rng = np.random.default_rng(0); idx = rng.integers(0, len(n), (boot, len(n)))
    ratio = sb[idx].sum(1) / sa[idx].sum(1); lo, hi = np.percentile(ratio, [2.5, 97.5])
    return {"kld_A": float(sa.sum() / n.sum()), "kld_B": float(sb.sum() / n.sum()), "ratio": float(sb.sum() / sa.sum()), "ci": [float(lo), float(hi)],
            "docs": int(len(n)), "positions": int(n.sum())}

def R(tag):
    f = f"{D}/{tag}/result.json"
    return json.load(open(f)) if os.path.exists(f) else None

NAMES = {"a0": "0 scales only", "a0s1": "0 scales only, seed 1 (noise)", "a1": "1 + LUT 256", "a2": "2 + monotone map 16", "a3": "3 + group scales (0.0625 bpw)",
         "a4": "4 + low-rank r16", "a5": "5 + zero-point", "a5b": "5b + per-output bias", "c3": "ctl3: scales only, +0.0625 bpw to K", "c4": "ctl4: scales only, + low-rank bpw to K"}
CTL = {"a3": "c3", "a4": "c4"}
out = {}; lines = []
for K in ("2.5", "4"):
    base = R(f"p1-K{K}-a0")
    if not base: continue
    lines.append(f"\n### K = {K}\n\n| arm | extra bpw | held-out gold KLD | vs arm 0 (ratio [95 % CI]) | vs equal-bytes baseline (ratio [95 % CI]) | held-out stop KL / last train KL | steps |\n|---|---|---|---|---|---|---|")
    for tag in ("a0", "a0s1", "a1", "a2", "a3", "a4", "a5", "a5b", "c3", "c4", "a6x", "a6y"):
        r = R(f"p1-K{K}-{tag}")
        if not r: continue
        sc = f"{D}/p1-K{K}-{tag}/score.f32"; b0 = f"{D}/p1-K{K}-a0/score.f32"
        v0 = pcmp(b0, sc) if tag != "a0" and os.path.exists(sc) else None
        cname = CTL.get(tag); vc = None
        if cname and R(f"p1-K{K}-{cname}"): vc = pcmp(f"{D}/p1-K{K}-{cname}/score.f32", sc)
        eq = vc or v0
        out[f"K{K}-{tag}"] = {"extra_bpw": r.get("extra_bpw", 0), "gold_kld": r["gold_kld"], "vs_a0": v0, "vs_equal_bytes": eq, "held_best": r["held_best"],
                             "train_kl_last": r["train_kl_last"], "steps": r["steps"]}
        fm = lambda v: "-" if v is None else f"{v['ratio']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}]"
        lines.append(f"| {NAMES.get(tag, tag)} | {r.get('extra_bpw', 0):.4f} | {r['gold_kld']:.5f} | {fm(v0)} | {fm(eq) if tag in ('a1','a2','a3','a4','a5','a5b','a6x','a6y') else '-'} | {r['held_best']:.5f} / {r['train_kl_last']:.5f} | {r['steps']} |")
json.dump(out, open(f"{D}/summary1.json", "w"), indent=1)
open(f"{D}/summary1.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
