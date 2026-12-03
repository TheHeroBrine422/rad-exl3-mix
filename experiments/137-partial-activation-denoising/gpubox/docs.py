#!/usr/bin/env python3
"""docs.py META POOLS LEDGERDOCS OUTDIR -- the document lists of #137's 0.8B goldens, rebuilt on gpubox: fit1 = g08-fit1's
documents from the ledger (cap 2048; checked against the ledger's scored ranges), search2 / search3 = d1110/more.sh's
draw (search pool minus the earlier slices' documents, random.Random(seed 2 / 3) shuffle, first 170, cap 2048), with
search1's documents from the ledger. Writes OUTDIR/{fit1,search2,search3}.txt (mkgold.py arguments)."""
import json, random, sys, os
meta, pools, led, od = sys.argv[1:5]
m = json.load(open(f"{meta}/kld.json"))["docs"]; p = json.load(open(pools))["pool"]; L = json.load(open(led))
os.makedirs(od, exist_ok=True)
bad = [(d, f, t, m[d]["tokens"], m[d]["score_from"]) for d, f, t in L["g08-fit1"]
       if (f, t) != (0, min(m[d]["tokens"], 2048) - 1) or m[d]["score_from"] != 0]
assert not bad, f"fit1 ranges differ from the ledger: {bad[:5]}"
lists = {"fit1": [d for d, _, _ in L["g08-fit1"]]}
used = {d for d, _, _ in L["g08-search1"]}
for name, seed in (("search2", 2), ("search3", 3)):
    v = [i for i in range(len(m)) if p[i] == "search" and i not in used]; random.Random(seed).shuffle(v)
    lists[name] = sorted(v[:170]); used |= set(lists[name])
for name, l in lists.items():
    open(f"{od}/{name}.txt", "w").write(" ".join(f"{i}:2048" for i in l) + "\n")
    print(name, len(l), "docs")
