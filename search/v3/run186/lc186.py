#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""lc186.py GOLDEN_DIR [--base pick] [--anchor uni] [--out OUT.json] ARM=ROWS ... -- #186 per-arm KL on the diagnostic
golden, grouped by script.

GOLDEN_DIR: kld.json + gen.u8 of the diagnostic golden (copied from ds8). ARM=ROWS: a radiance rows file (3 float32
per row; column 0 = KL). --base names the plain pick (default 'pick'), --anchor the uniform K2.375 reference
(default 'uni').
Rows file (radiance --kld-out, 4 float32 per row): [0] KL(ref || cand) per position, [1] candidate NLL of the next
token, [2] reference NLL, [3] top-1 agreement (0 / 1). Statistic: position-weighted mean over the gen rows of a group
(the board's gen-masked mean). Tails: share of gen rows with KL > 1 and > 3 nats; top-1 = mean of column 3.
Paired differences: arm - base, with a document-level bootstrap (2,000 resamples, seed 186): documents are resampled
with replacement and both arms are recomputed on the same resample; 95% percentile interval.
Recovery: (base - arm) / (base - anchor) per group: the share of the pick's gap to uniform that the arm closes.
Groups: doc100 (ver3-8k doc 100 = orig 4681), N-other (the other non-Latin docs), N (all non-Latin), N:<script>
(per script), E (English control), ALL (every document)."""
import json, sys

import numpy as np

args = sys.argv[1:]
opt = {"--base": "pick", "--anchor": "uni", "--out": None, "--mask": "gen"}
for k in list(opt):
    if k in args:
        i = args.index(k); opt[k] = args[i + 1]; del args[i:i + 2]
G = args[0]
ARMS = dict(a.split("=", 1) for a in args[1:])
base, anchor = opt["--base"], opt["--anchor"]
assert base in ARMS and anchor in ARMS, (base, anchor, list(ARMS))
m = json.load(open(f"{G}/kld.json")); N = m["rows"]; docs = m["docs"]
gen = np.fromfile(f"{G}/gen.u8", np.uint8).astype(bool)
assert gen.size == N, (gen.size, N)
if opt["--mask"] == "all":  # the brief's table: every position of every document, no gen mask
    gen = np.ones(N, bool)
elif opt["--mask"] != "gen":
    sys.exit("--mask gen|all")
doc = np.zeros(N, int)
for j, d in enumerate(docs):
    n = d["tokens"] - 1 - d["score_from"]; doc[d["row0"]:d["row0"] + n] = j
R = {k: np.fromfile(f, np.float32).reshape(N, -1).astype(float) for k, f in ARMS.items()}

rows_of = [np.where((doc == j) & gen)[0] for j in range(len(docs))]
is100 = np.array([d.get("parent") == "golden-ver3-8k" and d.get("pidx") == 100 for d in docs])
isN = np.array([d["set"] == "N" for d in docs]); isE = np.array([d["set"] == "E" for d in docs])
groups = {"doc100": is100, "N-other": isN & ~is100, "N": isN, "E": isE, "ALL": np.ones(len(docs), bool)}
for s in sorted({d["script"] for d in docs if d["set"] == "N"}):
    groups[f"N:{s}"] = isN & np.array([d["script"] == s for d in docs])


# per-document sums over the gen rows (the bootstrap works on these: a resample is a multiset of documents)
DS = {}
for k in ARMS:
    DS[(k, "kl")] = np.array([R[k][rows_of[j], 0].sum() for j in range(len(docs))])
    DS[(k, "t1")] = np.array([R[k][rows_of[j], 3].sum() for j in range(len(docs))])
NG = np.array([len(rows_of[j]) for j in range(len(docs))], float)


def stat(x, dsel, kind="kl"):
    """mean over the gen rows of the selected documents (kind: 'kl' or 't1' = top-1 agreement)"""
    dsel = np.asarray(dsel, int)
    return float(DS[(x, kind)][dsel].sum() / NG[dsel].sum()) if NG[dsel].sum() else float("nan")


def boot(a, b, dsel, kind="kl", B=2000, seed=186):
    """paired document bootstrap of mean(a) - mean(b) over the gen rows of dsel (a, b: arm names)"""
    dsel = np.asarray(dsel, int); rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(dsel), (B, len(dsel)))
    sa = DS[(a, kind)][dsel][pick].sum(1) / NG[dsel][pick].sum(1)
    sb = DS[(b, kind)][dsel][pick].sum(1) / NG[dsel][pick].sum(1)
    point = stat(a, dsel, kind) - stat(b, dsel, kind)
    lo, hi = np.percentile(sa - sb, [2.5, 97.5])
    return float(point), float(lo), float(hi)


res = {"golden": G, "base": base, "anchor": anchor, "groups": {}}
names = list(ARMS)
print("group".ljust(16), "docs".rjust(4), "rows".rjust(6), "".join(k.rjust(12) for k in names))
for g, mask in groups.items():
    ds = list(np.where(mask)[0])
    if not ds: continue
    vals = {k: stat(k, ds) for k in names}
    t1 = {k: stat(k, ds, "t1") for k in names}
    gi = {k: float(np.mean(np.concatenate([R[k][rows_of[j], 0] for j in ds]) > 1)) for k in names} if ds else {}
    g3 = {k: float(np.mean(np.concatenate([R[k][rows_of[j], 0] for j in ds]) > 3)) for k in names} if ds else {}
    nrows = int(sum(len(rows_of[j]) for j in ds))
    gap = vals[base] - vals[anchor]
    res["groups"][g] = {"docs": len(ds), "rows": nrows, "mean_kl": vals, "top1": t1, "share_kl_gt1": gi,
                        "share_kl_gt3": g3, "gap_base_minus_anchor": gap,
                        "vs_base": {}, "vs_base_top1": {}, "recovery": {}}
    for k in names:
        if k == base: continue
        res["groups"][g]["vs_base"][k] = list(boot(k, base, ds))
        res["groups"][g]["vs_base_top1"][k] = list(boot(k, base, ds, kind="t1"))
        res["groups"][g]["recovery"][k] = (vals[base] - vals[k]) / gap if gap else float("nan")
    print(g.ljust(16), str(len(ds)).rjust(4), str(nrows).rjust(6), "".join(f"{vals[k]:12.4f}" for k in names))
    print("".ljust(22), "".join(f"{('>1:' + format(gi[k], '.1%')):>12s}" for k in names))
    print("".ljust(22), "".join(f"{('top1:' + format(t1[k], '.1%')):>12s}" for k in names))
print(f"\nDiffs vs {base} (arm - {base}), doc-bootstrap 95% CI; recovery = ({base} - arm) / ({base} - {anchor}); {anchor} is the anchor (not listed)")
for g in groups:
    if g not in res["groups"]: continue
    r = res["groups"][g]
    for k, (p, lo, hi) in r["vs_base"].items():
        if k == anchor: continue
        rec = r["recovery"][k]; q, ql, qh = r["vs_base_top1"][k]
        print(f"  {g:16s} {k:12s} KL {p:+.4f} [{lo:+.4f}, {hi:+.4f}]  recovery {rec:+.0%}   top1 {q:+.4f} [{ql:+.4f}, {qh:+.4f}]")
if opt["--out"]:
    json.dump(res, open(opt["--out"], "w"), indent=1)
