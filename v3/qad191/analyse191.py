#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""analyse191.py PLAN.json WORKDIR OUTDIR [--reps 2000] -- (w170) #191's readout (RULES191 / plan191.json "analysis"):
per arm the mean KL over the judge sets' gen rows (torch path with A8: WORKDIR/judge/ARM-SET.npz; pooled and per set),
main effects and two-way interactions of L, B, T, Q, D as contrasts of log KL over the 16 design arms (mean over the
arms at + minus the mean at -; for XY the sign of X.Y), each with a 95% CI from a per-document bootstrap (documents
resampled within each set, jointly for all arms, seed 0), every arm vs the reference (D- S-only) and vs the untrained
control (paired ratios, same bootstrap); the served path (WORKDIR/served/ARM/score-SET.json.rows) for the L-off arms:
their main effects in the half fraction (B, T, Q, D), torch vs served per arm. Writes OUTDIR/perdoc.json (per-doc KL
sums: the raw results), OUTDIR/analysis.json and OUTDIR/tables.md."""
import argparse, itertools, json, os, sys

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("plan"); ap.add_argument("work"); ap.add_argument("out")
ap.add_argument("--reps", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
P = json.load(open(a.plan)); sets = P["judge"]["sets"]; F = "LBTQD"
arms = [x for x in P["arms"] if not x.get("ref")]; ref = [x for x in P["arms"] if x.get("ref")][0]
os.makedirs(a.out, exist_ok=True)


def doc_sums_served(golden, rows):
    m = json.load(open(f"{golden}/kld.json")); gen = np.fromfile(f"{golden}/gen.u8", np.uint8).astype(bool)
    K = np.fromfile(rows, np.float32).reshape(-1, 4)
    s = [float(K[d["row0"]:d["row0"] + d["tokens"] - 1 - d["score_from"], 0][gen[d["row0"]:d["row0"] + d["tokens"] - 1 - d["score_from"]]].astype(np.float64).sum())
         for d in m["docs"]]
    n = [int(gen[d["row0"]:d["row0"] + d["tokens"] - 1 - d["score_from"]].sum()) for d in m["docs"]]
    return np.array(s), np.array(n)


# per-doc sums: torch[name][set] = (sums, rows)
names = [x["name"] for x in P["arms"]] + ["ctl"]
torch_ = {}; N = {}
for nm in names:
    torch_[nm] = {}
    for s in sets:
        f = f"{a.work}/judge/{nm}-{s}.npz"
        if not os.path.exists(f): continue
        z = np.load(f); torch_[nm][s] = z["sums"].astype(np.float64)
        if s in N: assert np.array_equal(N[s], z["rows"]), (nm, s)
        else: N[s] = z["rows"].astype(np.float64)
served = {}
for nm in names + ["asis"]:
    for s in sets:
        f = f"{a.work}/served/{nm}/score-{s}.json.rows"
        if os.path.exists(f):
            sm, n = doc_sums_served(sets[s], f); served.setdefault(nm, {})[s] = sm
            assert np.array_equal(n, N[s]), (nm, s, "served rows differ from the torch rows")
json.dump({"rows": {s: N[s].astype(int).tolist() for s in N}, "torch": {k: {s: v.tolist() for s, v in d.items()} for k, d in torch_.items()},
           "served": {k: {s: v.tolist() for s, v in d.items()} for k, d in served.items()}}, open(f"{a.out}/perdoc.json", "w"))
complete = [nm for nm in names if all(s in torch_[nm] for s in sets)]
rng = np.random.default_rng(a.seed)
B = {s: rng.integers(0, len(N[s]), size=(a.reps, len(N[s]))) for s in sets}      # one resample of each set's docs a replicate


def kl(src, nm, which=None, idx=None):
    """pooled (or one set's) mean KL of an arm; idx: {set: doc index array} (bootstrap) or None"""
    ss = [which] if which else list(sets)
    num = sum((src[nm][s][idx[s]] if idx else src[nm][s]).sum() for s in ss)
    den = sum((N[s][idx[s]] if idx else N[s]).sum() for s in ss)
    return num / den


def boot(fn):
    """fn(idx or None) -> value; returns (point, lo, hi)"""
    v = fn(None); bs = np.array([fn({s: B[s][r] for s in sets}) for r in range(a.reps)])
    return float(v), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def contrasts(src, design, which=None, labels=None):
    """main effects + two-way interactions of log KL over design arms (each: name + factor levels)"""
    fs = labels or F
    terms = [(f,) for f in fs] + list(itertools.combinations(fs, 2))
    sign = {t: np.array([np.prod([1 if x[f] else -1 for f in t]) for x in design]) for t in terms}
    def eff(idx):
        lk = np.log([kl(src, x["name"], which, idx) for x in design])
        return {t: lk[sign[t] > 0].mean() - lk[sign[t] < 0].mean() for t in terms}
    pt = eff(None); bs = [eff({s: B[s][r] for s in sets}) for r in range(a.reps)]
    out = {}
    for t in terms:
        v = np.array([b[t] for b in bs])
        out["".join(t)] = {"effect": pt[t], "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)),
                           "pct": float(np.expm1(pt[t]) * 100), "pct_lo": float(np.expm1(np.percentile(v, 2.5)) * 100),
                           "pct_hi": float(np.expm1(np.percentile(v, 97.5)) * 100)}
    return out


R = {"complete": complete, "arms": {}}
for nm in complete:
    R["arms"][nm] = {"kl": float(kl(torch_, nm)), **{f"kl_{s}": float(kl(torch_, nm, s)) for s in sets}}
    for other in ("ctl", ref["name"]):
        if other in complete and other != nm:
            p, lo, hi = boot(lambda idx, nm=nm, o=other: kl(torch_, nm, None, idx) / kl(torch_, o, None, idx))
            R["arms"][nm][f"vs_{other}"] = [p, lo, hi]
            for s in sets:
                p, lo, hi = boot(lambda idx, nm=nm, o=other, s=s: kl(torch_, nm, s, idx) / kl(torch_, o, s, idx))
                R["arms"][nm][f"vs_{other}_{s}"] = [p, lo, hi]
design = [x for x in arms if x["name"] in complete]
if len(design) == 16:
    R["effects"] = contrasts(torch_, design)
    R["effects_by_set"] = {s: contrasts(torch_, design, s) for s in sets}
sv = [x for x in arms if not x["L"] and x["name"] in served and all(s in served[x["name"]] for s in sets)]
if served:
    R["served"] = {nm: {"kl": float(kl(served, nm)), **{f"kl_{s}": float(kl(served, nm, s)) for s in sets}} for nm in served if all(s in served[nm] for s in sets)}
    for nm in R["served"]:
        if nm in complete:
            R["served"][nm]["torch_over_served"] = float(kl(torch_, nm) / kl(served, nm))
            for s in sets: R["served"][nm][f"torch_over_served_{s}"] = float(kl(torch_, nm, s) / kl(served, nm, s))
        if "ctl" in served and nm != "ctl":
            R["served"][nm]["vs_ctl"] = list(boot(lambda idx, nm=nm: kl(served, nm, None, idx) / kl(served, "ctl", None, idx)))
    if len(sv) == 8:
        R["served_effects"] = {k: v for k, v in contrasts(served, sv, labels="BTQD").items() if len(k) == 1}
json.dump(R, open(f"{a.out}/analysis.json", "w"), indent=1)

# tables
L = []
if "effects" in R:
    L.append("| term | effect on KL | 95% CI | " + " | ".join(f"{s} alone" for s in sets) + " |")
    L.append("|---|---|---|" + "---|" * len(sets))
    for t, e in R["effects"].items():
        L.append(f"| {t} | {e['pct']:+.2f}% | [{e['pct_lo']:+.2f}, {e['pct_hi']:+.2f}] | " +
                 " | ".join(f"{R['effects_by_set'][s][t]['pct']:+.2f}% [{R['effects_by_set'][s][t]['pct_lo']:+.2f}, {R['effects_by_set'][s][t]['pct_hi']:+.2f}]" for s in sets) + " |")
    L.append("")
L.append("| arm | L B T Q D | KL (pooled) | " + " | ".join(sets) + " | vs reference | vs untrained |")
L.append("|---|---|---|" + "---|" * len(sets) + "---|---|")
for nm in complete:
    x = R["arms"][nm]; fl = next((y for y in P["arms"] if y["name"] == nm), None)
    lv = " ".join("+" if fl[f] else "-" for f in F) if fl else "untrained"
    def rr(k): return f"{x[k][0]:.4f} [{x[k][1]:.4f}, {x[k][2]:.4f}]" if k in x else "-"
    L.append(f"| {nm} | {lv} | {x['kl']:.5f} | " + " | ".join(f"{x['kl_' + s]:.5f}" for s in sets) + f" | {rr('vs_' + ref['name'])} | {rr('vs_ctl')} |")
if "served" in R:
    L += ["", "| arm (served) | KL | " + " | ".join(sets) + " | torch / served | vs untrained |", "|---|---|" + "---|" * len(sets) + "---|---|"]
    for nm, x in R["served"].items():
        L.append(f"| {nm} | {x['kl']:.5f} | " + " | ".join(f"{x['kl_' + s]:.5f}" for s in sets) +
                 f" | {x.get('torch_over_served', float('nan')):.4f} | " + (f"{x['vs_ctl'][0]:.4f} [{x['vs_ctl'][1]:.4f}, {x['vs_ctl'][2]:.4f}]" if "vs_ctl" in x else "-") + " |")
if "served_effects" in R:
    L += ["", "| served main effect (L-off half) | effect | 95% CI |", "|---|---|---|"]
    for t, e in R["served_effects"].items(): L.append(f"| {t} | {e['pct']:+.2f}% | [{e['pct_lo']:+.2f}, {e['pct_hi']:+.2f}] |")
open(f"{a.out}/tables.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
