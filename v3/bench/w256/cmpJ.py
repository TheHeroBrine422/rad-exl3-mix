#!/usr/bin/env python3
"""cmpJ.py GOLDEN A.rows B.rows [--label L] [--slices 4] [--top 6] [--json OUT] -- w256: two radiance --kld-ref reads of the same
golden on its scored (gen-mask) rows: pooled mean KLD of A and B, B / A as the paired per-document ratio sum(B) / sum(A) with a
document-bootstrap 95 % CI (4000 resamples, seed 0), the same per disjoint slice (document i in slice i % SLICES), the worst
documents by |sum B - sum A| (their share of the total difference) and the pooled ratio without the top 3, the fraction of
byte-identical rows. cmp.py's classes: |dKLD| <= 1e-5 equivalent; |rel| <= 0.1 % with the CI covering 1 rounding-level."""
import json, sys
import numpy as np

def arg(k, d):
    return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d

def boot(sa, sb, rng, n=4000):
    i = rng.integers(0, len(sa), (n, len(sa)))
    r = sb[i].sum(1) / sa[i].sum(1)
    return np.percentile(r, [2.5, 97.5])

def main():
    g, pa, pb = sys.argv[1:4]
    label, S, top = arg("--label", ""), arg("--slices", 4), arg("--top", 6)
    m = json.load(open(f"{g}/kld.json"))
    A = np.fromfile(pa, np.float32).reshape(-1, 4); B = np.fromfile(pb, np.float32).reshape(-1, 4)
    gen = np.fromfile(f"{g}/gen.u8", np.uint8).astype(bool)
    assert A.shape == B.shape and len(gen) == len(A), (A.shape, B.shape, len(gen))
    a = A[:, 0].astype(np.float64); b = B[:, 0].astype(np.float64)
    sa, sb, n, tok = [], [], [], []
    for d in m["docs"]:
        s = slice(d["row0"], d["row0"] + d["tokens"] - 1 - d["score_from"]); mk = gen[s]
        sa.append(a[s][mk].sum()); sb.append(b[s][mk].sum()); n.append(int(mk.sum())); tok.append(d["tokens"])
    sa, sb, n, tok = map(np.array, (sa, sb, n, tok))
    idx = np.arange(len(n)); ok = n > 0
    rng = np.random.default_rng(0)
    def stat(sel):
        x, y, k = sa[sel], sb[sel], n[sel]
        lo, hi = boot(x, y, rng)
        ka, kb = x.sum() / k.sum(), y.sum() / k.sum()
        rel = (kb - ka) / ka
        cls = "equivalent" if abs(kb - ka) <= 1e-5 else ("rounding-level" if abs(rel) <= 1e-3 and lo <= 1 <= hi else "differs")
        return {"docs": int(sel.sum()), "positions": int(k.sum()), "kld_a": ka, "kld_b": kb, "rel_pct": 100 * rel,
                "ratio_ci95": [float(lo), float(hi)], "class": cls}
    out = {"label": label, "a": pa, "b": pb, "pooled": stat(ok)}
    out["slices"] = [stat(ok & (idx % S == q)) for q in range(S)]
    dd = sb - sa
    order = np.argsort(-np.abs(dd))
    tot = dd.sum()
    out["worst"] = [{"doc": int(i), "tokens": int(tok[i]), "scored": int(n[i]), "kld_a": float(sa[i] / max(n[i], 1)),
                     "kld_b": float(sb[i] / max(n[i], 1)), "d_sum": float(dd[i]), "share_of_total_d": float(dd[i] / tot) if tot else 0.0}
                    for i in order[:top]]
    keep = ok.copy(); keep[order[:3]] = False
    out["pooled_wo_top3"] = stat(keep)
    gm = gen
    out["rows_identical_frac"] = float((A[gm] == B[gm]).all(axis=1).mean())
    out["max_row_dkld"] = float(np.abs(a - b)[gm].max())
    if "--json" in sys.argv: json.dump(out, open(arg("--json", ""), "w"), indent=1)
    p = out["pooled"]
    print(f"{label}: pooled {p['docs']} docs {p['positions']} rows: {p['kld_a']:.6f} -> {p['kld_b']:.6f} rel {p['rel_pct']:+.4f} % "
          f"CI [{p['ratio_ci95'][0]:.4f}, {p['ratio_ci95'][1]:.4f}] {p['class']}; w/o top 3 {out['pooled_wo_top3']['rel_pct']:+.4f} % "
          f"CI [{out['pooled_wo_top3']['ratio_ci95'][0]:.4f}, {out['pooled_wo_top3']['ratio_ci95'][1]:.4f}]; identical rows {out['rows_identical_frac']:.4f}")
    for q, s in enumerate(out["slices"]):
        print(f"   slice {q}/{S}: {s['docs']} docs {s['positions']} rows rel {s['rel_pct']:+.4f} % CI [{s['ratio_ci95'][0]:.4f}, {s['ratio_ci95'][1]:.4f}]")
    print("   worst: " + "; ".join(f"doc {w['doc']} ({w['tokens']} tok) {w['kld_a']:.4f}->{w['kld_b']:.4f} share {100 * w['share_of_total_d']:+.0f} %" for w in out["worst"]))

if __name__ == "__main__":
    main()
