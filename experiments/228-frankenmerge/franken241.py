#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""franken241.py GOLDEN ROWSDIR -- w241's readout: IQR-V4 vocabulary-weighted heads (h40 / h45 / h50) and our own uniform
exl3i heads at about the same bytes (u3875 / u4875) on the released 2.50 / 3.00 trunks, each vs the released container
(B<size>) on jc228's gen rows, paired per-document bootstrap (cmp214.paired: 2,000 resamples, seed 0). Rows:
ROWSDIR/<NAME>.json.rows. Sizes: head bytes from radls (weights + ids + vrow), bpw delta = bytes x 8 / 26,895,998,464.
The equal-size column converts a KL ratio into bpw on the released ladder's own slope between B2.50 and B3.00
(ln KL per bpw) and subtracts the head's extra bpw: > 0 means the arm beats the ladder at equal size."""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "qad", "qad214"))
import cmp214                                                    # noqa: E402

G, D = sys.argv[1:3]
NP = 26_895_998_464
BASE_HEAD = {"2.50": 437_798_400, "3.00": 517_260_800}          # exl3i mad R16 K2.75 / K3.25 (radls)
ARM_HEAD = {"h40": 638_942_848, "h45": 718_241_408, "h50": 797_867_648,   # IQR-V4 classes + ids + vrow (hfslice totals)
            "u3875": 616_588_800, "u4875": 775_513_600}                  # our K3.875 / K4.875 heads (3.75 / 5.00 releases)
LABEL = {"h40": "IQR 4.0 b vocab head (IQ2R-V4's)", "h45": "IQR 4.5 b vocab head (IQ4R-V4's)",
         "h50": "IQR 5.0 b vocab head (IQ6R-V4's)", "u3875": "our uniform K3.875 head", "u4875": "our uniform K4.875 head"}


def rows(nm):
    p = f"{D}/{nm}.json.rows"
    return cmp214.doc_sums(G, p) if os.path.exists(p) else (None, None)


base = {z: rows(f"B{z}") for z in ("2.50", "3.00")}
n = next(v[1] for v in base.values() if v[1] is not None)
slope = None
if all(v[0] is not None for v in base.values()):
    slope = math.log(base["2.50"][0].sum() / base["3.00"][0].sum()) / 0.5
    print(f"ladder slope (B2.50 -> B3.00): {slope:.3f} ln KL per bpw\n")
print("| trunk | head | head MB | Δ bpw | KL / gen row | ratio vs B [95 % CI] | docs better | equal-size gain (bpw) |")
print("|---|---|---|---|---|---|---|---|")
for z in ("2.50", "3.00"):
    xb, nb = base[z]
    if xb is None: continue
    print(f"| {z} | released (exl3i K{'2.75' if z == '2.50' else '3.25'}) | {BASE_HEAD[z] / 1e6:.1f} | 0 | {xb.sum() / n.sum():.6f} | 1 | — | — |")
    for a in ("h40", "u3875", "h45", "h50", "u4875"):
        x, na = rows(f"F{z}-{a}")
        if x is None: continue
        assert (na == n).all()
        r = cmp214.paired(xb, x, n)
        dbpw = (ARM_HEAD[a] - BASE_HEAD[z]) * 8 / NP
        eq = f"{-math.log(r['ratio']) / slope - dbpw:+.3f}" if slope else "—"
        print(f"| {z} | {LABEL[a]} | {ARM_HEAD[a] / 1e6:.1f} | {dbpw:+.4f} | {x.sum() / n.sum():.6f} | {r['ratio']:.4f} "
              f"[{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | {r['docs_better']} / {int((n > 0).sum())} | {eq} |")
print("\nIQR head vs our uniform head of about the same bytes (same trunk):\n")
print("| trunk | IQR head vs ours | MB (IQR / ours) | ratio [95 % CI] | docs better |\n|---|---|---|---|---|")
for z in ("2.50", "3.00"):
    for h, u in (("h40", "u3875"), ("h50", "u4875")):
        (xh, _), (xu, _) = rows(f"F{z}-{h}"), rows(f"F{z}-{u}")
        if xh is None or xu is None: continue
        r = cmp214.paired(xu, xh, n)
        print(f"| {z} | {h} vs {u} | {ARM_HEAD[h] / 1e6:.0f} / {ARM_HEAD[u] / 1e6:.0f} | {r['ratio']:.4f} [{r['ci95'][0]:.4f}, "
              f"{r['ci95'][1]:.4f}] | {r['docs_better']} / {int((n > 0).sum())} |")
# the gate: the released container through this branch's plugin (B2.50) vs the stock plugin of the same install (S2.50),
# and vs the queue's read of the same container (JC-UN2.50, another build / card), when present
for a, b in (("S2.50", "B2.50"), ("JC-UN2.50", "B2.50"), ("JC-UN3.00", "B3.00")):
    pa, pb = f"{D}/{a}.json.rows", f"{D}/{b}.json.rows"
    if not (os.path.exists(pa) and os.path.exists(pb)): continue
    A = np.fromfile(pa, np.float32).reshape(-1, 4); B = np.fromfile(pb, np.float32).reshape(-1, 4)
    xa, _ = cmp214.doc_sums(G, pa); xb2, _ = cmp214.doc_sums(G, pb)
    print(f"\n{b} vs {a}: KL {xb2.sum() / n.sum():.6f} vs {xa.sum() / n.sum():.6f} (diff {(xb2.sum() - xa.sum()) / n.sum():+.2e}), "
          f"max |row KL diff| {float(np.abs(A[:, 0] - B[:, 0]).max()):.3e}, rows byte-identical: {bool((A == B).all())}")
