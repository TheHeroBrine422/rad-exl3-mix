#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""collect143.py SPECS143 RESULTS DOCSDIR W129_SPECS W129_RESULTS W129_DOCS MENU OUTDIR [--census DIR] -- #173-02 (w143):
the A8 rows as fit obs + the A8 vs f16 comparisons (RULES-173-02.md).
  OUTDIR/a8rows143.obs.jsonl   one obs per scored mix: tag TAG@fit129, assign (menu names; V2's head = u2.75 and
                               embedding = base, as w129's fit129h2 rows), label fit129, mode a8, kld, se (delta-method
                               SE of log KLD / KLD(A8 uniform K2.5) on the shared documents), size, block, kind
  OUTDIR/collect143.json       rows + C1 (per level A8 / f16 log ratio on the same documents, bootstrap CI) + C2 (per
                               swap: log(swap / base) in A8 and in f16, the difference with a paired CI) + missing /
                               census-failed rows
Bootstrap: 2,000 resamples of documents, seed 1730."""
import json, math, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools", "search", "v3"))
import menu as MN  # noqa: E402

ANCHOR = "w143-c1-u-k2.5"
OFFSET0 = 8255936
V2_HEAD, V2_EMB = "u2.75", "base"
NB, SEED = 2000, 1730


def load(specs, results, docsdir, strip=False):
    S = {}; R = {}; D = {}
    for l in open(specs):
        s = json.loads(l); S[s["tag"]] = s
    for l in open(results):
        r = json.loads(l)
        if r.get("fail") or r.get("slice") != "fit129": continue
        t = re.sub(r"\.r\d+$", "", r["tag"]) if strip else r["tag"]
        if t in S:
            R[t] = r
            d = json.load(open(f"{docsdir}/{r['tag']}-fit129.json"))
            D[t] = np.array([x for pn in sorted(d) for x in d[pn]], float)
    return S, R, D


def lse(D, terms):
    z = 0.0
    for k, c in terms:
        a = D[k][:, 0]; z = z + c * a / a.sum()
    return float(np.sqrt(np.sum((z - np.mean(z)) ** 2) * len(z) / max(len(z) - 1, 1)))


def boot(D, terms, rng_idx):
    """point and 95 % CI of sum_k c_k log(sum KL_k) over the bootstrap document resamples"""
    pt = sum(c * math.log(D[k][:, 0].sum()) for k, c in terms)
    bs = np.zeros(len(rng_idx))
    for k, c in terms:
        a = D[k][:, 0]; bs += c * np.log(a[rng_idx].sum(axis=1))
    return {"log": pt, "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "se": float(bs.std())}


def main(argv):
    specs, results, docsdir, s129, r129, d129, menu, out = argv[:8]
    cen = argv[argv.index("--census") + 1] if "--census" in argv else None
    os.makedirs(out, exist_ok=True)
    M = MN.Menu.load(menu)
    S, R, D = load(specs, results, docsdir)
    S9, R9, D9 = load(s129, r129, d129, strip=True)
    bad = {}
    if cen:
        for t in R:
            p = f"{cen}/{t}.rc"
            if not os.path.exists(p): bad[t] = "no census"
            elif open(p).read().strip() != "0": bad[t] = "census mismatch"
    rows = []
    for t, s in S.items():
        if t not in R or t in bad: continue
        m = s["w143"]; a = dict(s["mix"]["levels"])
        a[MN.HEAD] = V2_HEAD if m["head"] == "base" else m["head"]
        a[MN.EMB] = V2_EMB if m["emb"] == "base" else m["emb"]
        se = 0.0 if t == ANCHOR or ANCHOR not in D else lse(D, [(t, 1), (ANCHOR, -1)])
        rows.append({"tag": f"{t}@fit129", "assign": a, "label": "fit129", "mode": "a8", "kld": R[t]["kld"], "se": se,
                     "size": round(M.bpw(a) + OFFSET0 * 8 / M.P, 4), "kind": m["kind"], "block": m["block"], "bpw_meas": R[t]["bpw"]})
    with open(f"{out}/a8rows143.obs.jsonl", "w") as f:
        for o in rows: f.write(json.dumps(o) + "\n")
    # document order must agree between w129's rows and ours (same golden): check the per-doc token counts
    n0 = D9[next(iter(D9))][:, 1]
    for t, d in D.items(): assert np.array_equal(d[:, 1], n0), t
    rng = np.random.default_rng(SEED); idx = rng.integers(0, len(n0), size=(NB, len(n0)))
    rep = {"rows": len(rows), "missing": sorted(t for t in S if t not in R), "census_bad": bad, "docs": int(len(n0)), "C1": {}, "C2": {}, "A": {}}
    for t, s in S.items():
        m = s["w143"]; src = m.get("src")
        if t not in D: continue
        if m["block"] == "C1" and src in D9:
            DD = {"a8": D[t], "f16": D9[src]}
            rep["C1"][f"{m['base']:g}"] = {"a8": R[t]["kld"], "f16": R9[src]["kld"], **boot(DD, [("a8", 1), ("f16", -1)], idx)}
        if m["block"] == "C2" and src in D9:
            b8 = f"w143-c1-u-k{m['base']:g}"; b16 = f"w129-u-k{m['base']:g}"
            if b8 in D and b16 in D9:
                DD = {"s8": D[t], "b8": D[b8], "s16": D9[src], "b16": D9[b16]}
                rep["C2"][t] = {"a8": boot(DD, [("s8", 1), ("b8", -1)], idx), "f16": boot(DD, [("s16", 1), ("b16", -1)], idx),
                                "diff": boot(DD, [("s8", 1), ("b8", -1), ("s16", -1), ("b16", 1)], idx)}
        if m["block"] in ("A1", "A2", "B"):
            rep["A"][t] = {"kld": R[t]["kld"], "bpw": R[t]["bpw"], "block": m["block"]}
            if m["block"] in ("A2", "B") and m["kind"] == "G":
                b = "w143-a1-u-k1-hu1.5-e2" if m["block"] == "A2" else "w143-b-u-k7-hu7-e5"
                if b in D: rep["A"][t]["vs_base"] = boot({"s": D[t], "b": D[b]}, [("s", 1), ("b", -1)], idx)
    json.dump(rep, open(f"{out}/collect143.json", "w"), indent=1)
    print(f"rows {len(rows)} (missing {len(rep['missing'])}, census bad {len(bad)}), docs {len(n0)}")
    print("C1 A8 / f16 per level:")
    for k, v in sorted(rep["C1"].items(), key=lambda kv: float(kv[0])):
        print(f"  K{k:<5} f16 {v['f16']:.5f} a8 {v['a8']:.5f}  log r {v['log']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]")
    print("C2 swap ratios (log swap / base), A8 vs f16:")
    for t, v in sorted(rep["C2"].items()):
        print(f"  {t:36s} a8 {v['a8']['log']:+.4f}  f16 {v['f16']['log']:+.4f}  diff {v['diff']['log']:+.4f} [{v['diff']['lo']:+.4f}, {v['diff']['hi']:+.4f}]")
    print("A / B rows:")
    for t, v in sorted(rep["A"].items()):
        vb = v.get("vs_base")
        print(f"  {t:36s} kld {v['kld']:.5f} bpw {v['bpw']:.3f}" + (f"  vs base {vb['log']:+.4f} [{vb['lo']:+.4f}, {vb['hi']:+.4f}]" if vb else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
