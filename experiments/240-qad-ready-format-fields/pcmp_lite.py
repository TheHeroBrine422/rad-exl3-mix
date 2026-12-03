"""pcmp_lite.py -- paired per-document bootstrap of two evalq-format score files (numpy only; the numbers of tools/proxy2b/pcmp.py plus the CI of the ratio)."""
import json
import numpy as np

def pcmp(golden, a, b, boot=2000):
    """B vs A on one golden: gen-masked mean KLDs, ratio B/A with its 95 % bootstrap interval (documents resampled), diff and its SE"""
    m = json.load(open(f"{golden}/kld.json"))
    A = np.fromfile(a, np.float32).reshape(-1, 4); B = np.fromfile(b, np.float32).reshape(-1, 4)
    gen = A[:, 2] > 0; sa, sb, n = [], [], []
    for d in m["docs"]:
        k = d["tokens"] - 1 - d["score_from"]; s = slice(d["row0"], d["row0"] + k); gg = gen[s]
        sa.append(A[s, 0][gg].sum()); sb.append(B[s, 0][gg].sum()); n.append(gg.sum())
    sa, sb, n = map(np.asarray, (sa, sb, n))
    rng = np.random.default_rng(0); idx = rng.integers(0, len(n), (boot, len(n)))
    ratio = sb[idx].sum(1) / sa[idx].sum(1); lo, hi = np.percentile(ratio, [2.5, 97.5])
    d = (sb[idx].sum(1) - sa[idx].sum(1)) / n[idx].sum(1)
    return {"kld_A": float(sa.sum() / n.sum()), "kld_B": float(sb.sum() / n.sum()), "ratio": float(sb.sum() / sa.sum()), "ci": [float(lo), float(hi)],
            "diff": float((sb.sum() - sa.sum()) / n.sum()), "se": float(d.std()), "docs": int(len(n)), "positions": int(n.sum())}
