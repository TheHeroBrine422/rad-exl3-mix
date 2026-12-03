#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""analyze252.py [OUT_PREFIX] (box2; /data/q27/venv/bin/python -I) -- w252: V3 vs V3.1 on the report-only JN sets, host-emb and vram files, 2.00 .. 4.00.
Per set / variant / size: KL per scored row of both, ratio V3.1 / V3 with a 95 % paired per-document bootstrap CI (cmp214.doc_sums + cmp214.paired: the arithmetic of the finals' finread.py; per-document sums over the golden's
gen rows, never `all.kld.mean`), docs better / worse; per category (the set's `cell`) the same; and for JN-calib / JN-gap, host-emb: pooled with the finals' JV31 / JX31 reads (the queue's JV31-UN<S> = V3 and JV31-FIN<S>-ckpt-1e+07
= V3.1) only when the two sets agree: difference d = log r_JN - log r_final, bootstrapped over the documents of each set independently (2,000 resamples); agree iff the 95 % CI of d contains 0; the pooled ratio then
resamples the two sets' documents separately (stratified) and sums.  Writes OUT_PREFIX.json, OUT_PREFIX.md and OUT_PREFIX.docsums.json (per-document sums of every read)."""
import collections, json, os, sys
import numpy as np
sys.path.insert(0, "/data/q27/queue/code/tools/qad/qad214"); import cmp214

Q = "/data/q27"; R = f"{Q}/w252/reads"; SL = f"{Q}/queue/slices"; SC = f"{Q}/queue/scores"
SIZES = ["2.00", "2.50", "3.00", "3.50", "4.00"]; VARS = ["host-emb", "vram"]
SETS = {"calib": "JN-calib", "gap": "JN-gap", "ood": "JN-ood"}
FINALS = {"calib": ("JV31", "golden-v31ver"), "gap": ("JX31", "golden-v31x")}
REPS = 2000


def sums(g, rows):
    return cmp214.doc_sums(f"{SL}/{g}", rows)


def boot_ratio(xa, xb, idx, reps, rng):
    return np.array([xb[i].sum() / xa[i].sum() for i in (rng.choice(idx, len(idx)) for _ in range(reps))])


def paired_sub(xa, xb, n, idx):
    """cmp214.paired on a subset of documents (only docs with scored rows)"""
    idx = [i for i in idx if n[i] > 0]
    return cmp214.paired(xa[idx], xb[idx], n[idx]) | {"docs": len(idx), "rows": int(n[idx].sum()), "kld_v3": float(xa[idx].sum() / n[idx].sum()), "kld_v31": float(xb[idx].sum() / n[idx].sum())}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else f"{Q}/w252/analysis"
    res = {}; md = []; dsum = {"_doc": "per-document KL sums over the golden's gen rows (float, summed over rows) and the number of scored rows n per document, per set / variant / ver / size; a read's mean = sum(x) / sum(n)"}
    cats = {}
    for s in SETS:
        g = f"{SL}/golden-jn{s}"
        if not os.path.exists(f"{g}/.done"): continue
        meta = [json.loads(l) for l in open(f"{g}/corpus.meta.jsonl")]; cats[s] = meta
    for s, name in SETS.items():
        if s not in cats: continue
        for v in VARS:
            for sz in SIZES:
                a, b = f"{R}/JN{s}-v3-{v}-{sz}.json.rows", f"{R}/JN{s}-v31-{v}-{sz}.json.rows"
                if not (os.path.exists(a) and os.path.exists(b)): continue
                xa, n = sums(f"golden-jn{s}", a); xb, n2 = sums(f"golden-jn{s}", b); assert (n == n2).all()
                allidx = list(range(len(n)))
                dsum.setdefault(f"{name}/n", n.tolist()); dsum[f"{name}/{v}/v3/{sz}"] = [round(float(x), 5) for x in xa]; dsum[f"{name}/{v}/v31/{sz}"] = [round(float(x), 5) for x in xb]
                r = {"all": paired_sub(xa, xb, n, allidx), "cats": {}}
                r["all"]["top3_share_v3"] = float(np.sort(xa)[::-1][:3].sum() / xa.sum())         # how much of the V3 KL sum the 3 worst documents carry (a read dominated by a few documents has a wide CI)
                byc = collections.defaultdict(list)
                for i, m in enumerate(cats[s]): byc[m["cell"]].append(i)
                for c, idx in sorted(byc.items()): r["cats"][c] = paired_sub(xa, xb, n, idx)
                if "verylong" in byc: r["cats"]["(all but verylong)"] = paired_sub(xa, xb, n, [i for i in allidx if i not in set(byc["verylong"])])      # the 5 very long docs carry ~64 % of JN-ood's scored rows
                res[f"{name}/{v}/{sz}"] = r
                if v == "host-emb" and s in FINALS:       # pooling with the finals' set
                    pf, gf = FINALS[s]; un, fin = f"{SC}/{pf}-UN{sz}.json.rows", f"{SC}/{pf}-FIN{sz.replace('.', '')[:2]}-ckpt-1e+07.json.rows"
                    if os.path.exists(un) and os.path.exists(fin):
                        fa, nf = sums(gf, un); fb, nf2 = sums(gf, fin); assert (nf == nf2).all()
                        rng = np.random.default_rng(1); ia = np.array([i for i in allidx if n[i] > 0]); jf = np.array([i for i in range(len(nf)) if nf[i] > 0])
                        d = np.log(boot_ratio(xa, xb, ia, REPS, rng)) - np.log(boot_ratio(fa, fb, jf, REPS, rng))
                        dlo, dhi = np.percentile(d, [2.5, 97.5]); d0 = float(np.log(xb[ia].sum() / xa[ia].sum()) - np.log(fb[jf].sum() / fa[jf].sum()))
                        agree = bool(dlo <= 0 <= dhi)
                        pr = {"final_set": pf, "final_ratio": float(fb[jf].sum() / fa[jf].sum()), "final_docs": len(jf), "log_ratio_diff": d0, "diff_ci95": [float(dlo), float(dhi)], "agree": agree}
                        if agree:
                            pb = np.array([(xb[i1].sum() + fb[i2].sum()) / (xa[i1].sum() + fa[i2].sum()) for i1, i2 in ((rng.choice(ia, len(ia)), rng.choice(jf, len(jf))) for _ in range(REPS))])
                            plo, phi = np.percentile(pb, [2.5, 97.5])
                            pr["pooled"] = {"ratio": float((xb[ia].sum() + fb[jf].sum()) / (xa[ia].sum() + fa[jf].sum())), "ci95": [float(plo), float(phi)], "docs": len(ia) + len(jf)}
                        r["pool_with_final"] = pr
    json.dump(res, open(out + ".json", "w"), indent=1); json.dump(dsum, open(out + ".docsums.json", "w"))
    for s, name in SETS.items():
        for v in VARS:
            rows = [(sz, res.get(f"{name}/{v}/{sz}")) for sz in SIZES]
            if not any(x for _, x in rows): continue
            md.append(f"\n### {name}, {v} files: V3.1 / V3 (KL per scored row; ratio [95 % paired per-document bootstrap CI]; docs better / worse)\n")
            md.append("| size | docs | rows | V3 KL | V3.1 KL | ratio [CI] | better / worse | top-3 docs' share of V3 KL |\n|---|---|---|---|---|---|---|---|")
            for sz, x in rows:
                if not x: md.append(f"| {sz} | pending | | | | | | |"); continue
                a = x["all"]; md.append(f"| {sz} | {a['docs']} | {a['rows']} | {a['kld_v3']:.5f} | {a['kld_v31']:.5f} | {a['ratio']:.4f} [{a['ci95'][0]:.4f}, {a['ci95'][1]:.4f}] | {a['docs_better']} / {a['docs_worse']} | {100 * a['top3_share_v3']:.1f} % |")
            cl = sorted({c for _, x in rows if x for c in x["cats"]})
            md.append(f"\nper category (ratio [CI], docs):\n\n| category | " + " | ".join(SIZES) + " |\n|---|" + "---|" * len(SIZES))
            for c in cl:
                cells = []
                for sz, x in rows:
                    y = x["cats"].get(c) if x else None
                    cells.append("-" if not y else f"{y['ratio']:.3f} [{y['ci95'][0]:.3f}, {y['ci95'][1]:.3f}] ({y['docs']})")
                md.append(f"| {c} | " + " | ".join(cells) + " |")
            if v == "host-emb" and s in FINALS:
                md.append(f"\npooled with {FINALS[s][0]} (host-emb): difference of log ratios, JN - final [95 % CI]; pooled ratio only if the sets agree\n\n| size | final ratio | JN ratio | d [CI] | agree | pooled ratio [CI] (docs) |\n|---|---|---|---|---|---|")
                for sz, x in rows:
                    p = x.get("pool_with_final") if x else None
                    if not p: md.append(f"| {sz} | pending | | | | |"); continue
                    pl = p.get("pooled"); md.append(f"| {sz} | {p['final_ratio']:.4f} | {x['all']['ratio']:.4f} | {p['log_ratio_diff']:+.4f} [{p['diff_ci95'][0]:+.4f}, {p['diff_ci95'][1]:+.4f}] | {'yes' if p['agree'] else 'NO'} | "
                                                    + (f"{pl['ratio']:.4f} [{pl['ci95'][0]:.4f}, {pl['ci95'][1]:.4f}] ({pl['docs']})" if pl else "not pooled") + " |")
    open(out + ".md", "w").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": main()
