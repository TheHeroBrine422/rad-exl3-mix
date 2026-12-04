#!/usr/bin/env python3
"""tailcheck.py GOLDEN A.rows B.rows [CHUNK=64] -- w271: where two radiance --kld-ref reads differ, by document chunk. A read at
max-num-batched-tokens CHUNK feeds a document in launches of CHUNK rows and one tail launch of (fed tokens) % CHUNK rows. Prints, for
both readings of 'fed' (tokens, tokens - 1), how many differing rows lie outside the tail launch, and the tail lengths of the documents
with / without differing rows (all rows, not only scored ones). No per-document output."""
import json, sys
import numpy as np
g, pa, pb = sys.argv[1:4]; C = int(sys.argv[4]) if len(sys.argv) > 4 else 64
m = json.load(open(f"{g}/kld.json"))
A = np.fromfile(pa, np.float32).reshape(-1, 4); B = np.fromfile(pb, np.float32).reshape(-1, 4)
diff = (A != B).any(axis=1)
print(f"rows {len(A)}, differing {int(diff.sum())} ({diff.mean():.4%})")
for fed_off, name in ((0, "fed = tokens"), (1, "fed = tokens - 1")):
    outside = 0; inside = 0; tails_d = []; tails_s = []
    for d in m["docs"]:
        n = d["tokens"] - 1 - d["score_from"]; s = slice(d["row0"], d["row0"] + n)
        fed = d["tokens"] - fed_off; tail = fed % C; tail0 = fed - tail          # the tail launch feeds positions [tail0, fed)
        pos = d["score_from"] + np.arange(n)                                    # row i scores the prediction after position pos
        dd = diff[s]
        outside += int((dd & (pos < tail0)).sum()); inside += int((dd & (pos >= tail0)).sum())
        (tails_d if dd.any() else tails_s).append(tail)
    td, ts = np.array(tails_d), np.array(tails_s)
    h = lambda t: f"n {len(t)}, tail <17: {int((t < 17).sum())}, 17..32: {int(((t >= 17) & (t <= 32)).sum())}, 33..48: {int(((t >= 33) & (t <= 48)).sum())}, >=49: {int((t >= 49).sum())}"
    print(f"{name}: differing rows outside the tail launch {outside}, inside {inside}; docs with differences: {h(td)}; without: {h(ts)}")
