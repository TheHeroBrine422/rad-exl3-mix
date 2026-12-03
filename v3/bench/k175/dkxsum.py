#!/usr/bin/env python3
"""dkxsum.py RESDIR "RATES" SHAPES TAG... -- dkx.sh's variants: mean over rounds of the median us per shape, per rate and
tag, and each tag's ratio to the first; with --digest, whether every tag's y digest agrees with the first's.
(w137, fractional-K decode)"""
import csv, glob, sys
from collections import defaultdict

res, rates, shapes = sys.argv[1], sys.argv[2].split(), sys.argv[3].split(",")
tags = [a for a in sys.argv[4:] if not a.startswith("--")]
T = defaultdict(list); Y = defaultdict(set)
for f in glob.glob(f"{res}/r*-*-k*.csv"):
    r, t, k = f.split("/")[-1][:-4].split("-", 2)
    for d in csv.DictReader(open(f)):
        T[(k[1:], t, d["shape"])].append(float(d["us_median"]))
        if d.get("y_fnv"):
            Y[(k[1:], d["shape"])].add((t, d["y_fnv"]))
m = lambda v: sum(v) / len(v) if v else float("nan")
print(f"{'rate':>6s} {'tag':>8s} n " + " ".join(f"{s:>9s}" for s in shapes))
for k in rates:
    for t in tags:
        print(f"{k:>6s} {t:>8s} {len(T[(k, t, shapes[0])])} " + " ".join(f"{m(T[(k, t, s)]):9.1f}" for s in shapes))
    for t in tags[1:]:
        print(f"{'':>6s} {'/' + tags[0]:>8s}   " + " ".join(f"{m(T[(k, t, s)]) / m(T[(k, tags[0], s)]):9.3f}" for s in shapes) + f"  ({t})")
if "--digest" in sys.argv:
    bad = 0
    for (k, s), v in Y.items():
        ref = {y for t, y in v if t == tags[0]}
        if any(y not in ref for t, y in v if t in tags):
            bad += 1; print("digest differs", k, s, sorted(v))
    print(f"digests: {len(Y)} (rate, shape) groups, {bad} differ from {tags[0]}")
