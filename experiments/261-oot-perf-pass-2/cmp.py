#!/usr/bin/env python3
"""cmp.py GOLDEN A.rows B.rows [--label L] -- w253 equivalence of two radiance --kld-ref runs on the same golden.

Reads the .rows files (f32 x 4 per row: kl, nll_q, nll_p, top1). Reports, on the rows GOLDEN's gen.u8 marks (the scored
rows; the lead's rule: not `all`) and on all rows: mean KLD of A and B, absolute and relative difference, paired
per-document ratio sum(B)/sum(A) with a document-bootstrap 95 % CI (2000 resamples, seed 0), max per-row |dKLD| and
|d nll_q|, fraction of byte-identical rows, top-1 agreement of each and the fraction of rows whose top-1 flag differs.
Prints one JSON line. Classes (lead, user decision 12-02): |dKLD| <= 1e-5 'equivalent'; |rel| <= 0.1 % with the ratio CI
covering 1 'rounding-level'; else 'differs'."""
import json, sys
import numpy as np

def load(p):
    return np.fromfile(p, np.float32).reshape(-1, 4)

def main():
    g, pa, pb = sys.argv[1:4]
    label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else ""
    m = json.load(open(f"{g}/kld.json"))
    A, B = load(pa), load(pb)
    assert A.shape == B.shape, (A.shape, B.shape)
    gen = np.fromfile(f"{g}/gen.u8", np.uint8).astype(bool)
    assert len(gen) == len(A), (len(gen), len(A))
    out = {"label": label, "a": pa, "b": pb, "rows": int(len(A))}
    for name, mask in (("scored", gen), ("all", np.ones(len(A), bool))):
        a = A[:, 0].astype(np.float64); b = B[:, 0].astype(np.float64)
        sa, sb, n = [], [], []
        for d in m["docs"]:
            k = d["tokens"] - 1 - d["score_from"]
            s = slice(d["row0"], d["row0"] + k); mk = mask[s]
            sa.append(a[s][mk].sum()); sb.append(b[s][mk].sum()); n.append(mk.sum())
        sa, sb, n = map(np.array, (sa, sb, n))
        ok = n > 0
        sa, sb, n = sa[ok], sb[ok], n[ok]
        ka, kb = sa.sum() / n.sum(), sb.sum() / n.sum()
        rng = np.random.default_rng(0)
        ratios, diffs = [], []
        for _ in range(2000):
            i = rng.integers(0, len(n), len(n))
            ratios.append(sb[i].sum() / sa[i].sum()); diffs.append((sb[i].sum() - sa[i].sum()) / n[i].sum())
        lo, hi = np.percentile(ratios, [2.5, 97.5]); dlo, dhi = np.percentile(diffs, [2.5, 97.5])
        dk = np.abs(a - b)[mask]
        t1a, t1b = A[:, 3][mask], B[:, 3][mask]
        rel = (kb - ka) / ka
        cls = "equivalent" if abs(kb - ka) <= 1e-5 else ("rounding-level" if (abs(rel) <= 1e-3 and lo <= 1 <= hi) else "differs")
        out[name] = {"positions": int(n.sum()), "docs": int(len(n)), "kld_a": ka, "kld_b": kb, "diff": kb - ka, "rel_pct": 100 * rel,
                     "ratio": sb.sum() / sa.sum(), "ratio_ci95": [lo, hi], "diff_ci95": [dlo, dhi],
                     "max_row_dkld": float(dk.max()), "mean_row_dkld": float(dk.mean()),
                     "max_row_dnll_q": float(np.abs(A[:, 1].astype(np.float64) - B[:, 1])[mask].max()),
                     "rows_identical_frac": float((A[mask] == B[mask]).all(axis=1).mean()),
                     "top1_a": float(t1a.mean()), "top1_b": float(t1b.mean()), "top1_flag_differs_frac": float((t1a != t1b).mean()),
                     "class": cls}
    print(json.dumps(out))

if __name__ == "__main__":
    main()
