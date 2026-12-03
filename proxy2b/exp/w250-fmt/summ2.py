#!/usr/bin/env python3
"""summ2.py PHASE2_DIR PHASE1_DIR GOLDEN [PHASE0_DIR] -- phase-2 tables per tensor: P1 (arm 0, K2.5) / P2 (X bf16 trainable) / P3 (P2 -> requant -> heal)
and, for the mid-depth tensors, P4 (MXFP4 STE) / P5 (-> mad K2.5) / P6 (-> HEPH K3) against P1 and P1 with X at K4 / K3. Paired per-document bootstrap on the
golden (ratio vs P1 = arm 0 K2.5 of phase 1, < 1 = better). Sensitivity columns (NariQ l_c, measured swap-to-bf16 gain) from phase 0 (K2.5)."""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pcmp_lite import pcmp
D2, D1, G = sys.argv[1:4]; D0 = sys.argv[4] if len(sys.argv) > 4 else None
sys.argv = sys.argv[:1]
import mkjobs_p2 as M   # noqa: E402  (T = the 24 tensors; prints nothing without a mode arg: guarded below)
P1 = f"{D1}/p1-K2.5-a0/score.f32"
def R(tag):
    f = f"{D2}/{tag}/result.json"; return json.load(open(f)) if os.path.exists(f) else None
def C(tag, ref=P1):
    f = f"{D2}/{tag}/score.f32"; return pcmp(G, ref, f) if os.path.exists(f) else None
fm = lambda v: "-" if v is None else f"{v['ratio']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]"
nq = json.load(open(f"{D0}/nariq-K25.json"))["tensors"] if D0 and os.path.exists(f"{D0}/nariq-K25.json") else {}
swp = {}
for f in glob.glob(f"{D0}/swap-K25-bf16.*of*.jsonl") if D0 else []:
    for l in open(f):
        r = json.loads(l); swp[r["key"]] = r["kld"]
base = swp.get("BASE")
rows = []; out = {}
for tid, key, name, bi, j in M.T:
    p2, p3, p3rq = R(f"P2-{tid}"), R(f"P3-{tid}"), R(f"P3rq-{tid}")
    c2, c3 = C(f"P2-{tid}"), C(f"P3-{tid}")
    lc = np.mean([0.5 * v for n_, v in nq[key]["ip"].items() if n_ not in ("bf16", "2.5")]) if key in nq else None
    sg = (base - swp[key]) if base and key in swp else None
    out[tid] = {"type": name, "band": bi, "second": bool(j), "P2": c2, "P3": c3, "P3_requant": p3rq, "nariq": lc, "swap_gain": sg}
    rq = "-" if p3rq is None else "%.4f" % p3rq["requant_rel_err"]
    rows.append(f"| {tid} | {'early mid late'.split()[bi]}{' (2nd)' if j else ''} | {'-' if lc is None else '%.2e' % lc} | {'-' if sg is None else '%.2e' % sg} | {fm(c2)} | {fm(c3)} | {rq} |")
lines = ["| tensor | depth | NariQ l_c | swap-to-bf16 gain | P2 (bf16 trainable) vs P1 | P3 (requant + heal) vs P1 | requant rel. err |", "|---|---|---|---|---|---|---|"] + rows
# P4-P6 on the mid tensors
lines += ["", "| tensor | P4 MXFP4 (4.25 bpw) vs P1 | P1 with X at K4 vs P1 | P4 vs P1@K4 | P5 (-> mad K2.5) vs P1 | P6 (-> HEPH K3) vs P1 | P1 with X at K3 vs P1 | P6 vs P1@K3 |", "|---|---|---|---|---|---|---|---|"]
for tid, key, name, bi, j in M.T:
    if bi != 1 or j != 0: continue
    c4, c5, c6 = C(f"P4-{tid}"), C(f"P5-{tid}"), C(f"P6-{tid}"); k4, k3 = C(f"P1k4-{tid}"), C(f"P1k3-{tid}")
    v4k4 = pcmp(G, f"{D2}/P1k4-{tid}/score.f32", f"{D2}/P4-{tid}/score.f32") if k4 and c4 else None
    v6k3 = pcmp(G, f"{D2}/P1k3-{tid}/score.f32", f"{D2}/P6-{tid}/score.f32") if k3 and c6 else None
    out[tid].update({"P4": c4, "P5": c5, "P6": c6, "P1k4": k4, "P1k3": k3, "P4_vs_P1k4": v4k4, "P6_vs_P1k3": v6k3})
    lines.append(f"| {tid} | {fm(c4)} | {fm(k4)} | {fm(v4k4)} | {fm(c5)} | {fm(c6)} | {fm(k3)} | {fm(v6k3)} |")
# does phase-0 sensitivity predict the phase-2 gain?  (24 tensors; Spearman, and within-pair spread)
from scipy.stats import spearmanr
ks = [t for t in out if out[t]["P2"] and out[t]["P3"] and out[t]["nariq"] is not None]
if len(ks) > 5:
    g2 = [1 - out[t]["P2"]["ratio"] for t in ks]; g3 = [1 - out[t]["P3"]["ratio"] for t in ks]
    for nm, key in (("NariQ l_c", "nariq"), ("swap-to-bf16 gain", "swap_gain")):
        x = [out[t][key] for t in ks]
        lines += ["", f"Spearman({nm}, P2 gain) = {spearmanr(x, g2).statistic:+.2f}, Spearman({nm}, P3 gain) = {spearmanr(x, g3).statistic:+.2f} over {len(ks)} tensors"]
    lines += [f"Spearman(P2 gain, P3 gain) = {spearmanr(g2, g3).statistic:+.2f}; mean P3 / P2 gain share = {sum(g3) / sum(g2):.2f}"]
    pairs = [(a, b) for a in ks for b in ks if a.split("-", 1)[1] == b.split("-", 1)[1] and out[a]["second"] is False and out[b]["second"] is True and out[a]["band"] == out[b]["band"]]
    if pairs:
        lines += ["", "Within-pair spread (first vs second tensor of the same type and depth band), P2 / P3 ratio difference: " + ", ".join(f"{a}/{b}: {out[b]['P2']['ratio'] - out[a]['P2']['ratio']:+.3f} / {out[b]['P3']['ratio'] - out[a]['P3']['ratio']:+.3f}" for a, b in pairs)]
json.dump(out, open(f"{D2}/summary2.json", "w"), indent=1)
open(f"{D2}/summary2.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
