#!/usr/bin/env python3
"""rank1.py SUMMARY1.json -- the pre-registered ranking (README rule 1): per arm, ratio vs the equal-bytes baseline at K2.5 and K4 (best lr by the early-stop
slice), geometric mean over the two K, "helps" = CI upper < 1 at both K. Zero-byte arms use arm 0 as the baseline; arms 3 / 4 their controls. Also the
byte-adjusted ratio (slope interpolation) for the ~0-byte arms that cost 16 bit per output (zero-point, bias)."""
import json, sys, math
d = json.load(open(sys.argv[1]))
rows = []
for arm, name in (("a1", "LUT"), ("a2", "monotone map"), ("a3", "group scales"), ("a4", "low-rank r16"), ("a5", "zero-point"), ("a5b", "per-output bias")):
    r = {}
    for K in ("2.5", "4"):
        v = d.get(f"K{K}-{arm}")
        if v and v["vs_equal_bytes"]: r[K] = v
    if len(r) < 2: continue
    e = [r[K]["vs_equal_bytes"] for K in ("2.5", "4")]
    gm = math.exp(sum(math.log(x["ratio"]) for x in e) / 2)
    adj = [r[K].get("byte_adjusted_ratio") for K in ("2.5", "4")]
    rows.append((gm, arm, name, e, adj, all(x["ci"][1] < 1 for x in e), [r[K]["lr_mult"] for K in ("2.5", "4")], r["2.5"]["extra_bpw"]))
rows.sort()
print("| rank | arm | extra bpw | ratio K2.5 [CI] | ratio K4 [CI] | geo-mean | helps at both K | lr x (K2.5 / K4) | byte-adjusted K2.5 / K4 |\n|---|---|---|---|---|---|---|---|---|")
for i, (gm, arm, name, e, adj, ok, lr, bpw) in enumerate(rows, 1):
    f = lambda x: f"{x['ratio']:.4f} [{x['ci'][0]:.4f}, {x['ci'][1]:.4f}]"
    print(f"| {i} | {name} | {bpw:.4f} | {f(e[0])} | {f(e[1])} | {gm:.4f} | {'yes' if ok else 'no'} | {lr[0]} / {lr[1]} | " + " / ".join('-' if a is None else f"{a:.4f}" for a in adj) + " |")
