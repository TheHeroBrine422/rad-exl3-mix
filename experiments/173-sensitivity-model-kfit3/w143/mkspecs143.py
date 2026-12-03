#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkspecs143.py SPECS129.jsonl OUT.jsonl -- #173-02 (w143): w133's calplan173 first wave as rxrun.multi eval lines, every
mix A8 ("act": "a8g128" on every trunk weight: w132's hostd patch), scored on fit129 (w129's slice, so the rows share
documents with w129's 90 f16 rows). Blocks (RULES-173-02.md):
  A1  uniform K0.5 / 0.625 / 0.75 / 0.875 / 1 / 1.125 / 1.25, head u1.5, embedding e2                         7
  A2  base uniform K1 (u1.5, e2), each of 6 groups x 2 depth halves -> K0.625                                 12
  C1  w129's 20 uniform rows (K1.25-K7, V2 head / embedding) rescored in A8                                    20
  C2  w129's group swaps on the donor K-1 side (base 2.5 -> 1.5, base 4 -> 3), rescored in A8                  24
  B   uniform K7.5, uniform K7, K7 with ffn_gu -> K7.5, K7 with ffn_down -> K7.5 (head u7, embedding e5)        4
Each line carries "w143": {block, kind, base, donor, swapped (count), head, emb, src (the w129 tag it rescores)}."""
import collections, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tools", "search", "v3"))
import menu as MN  # noqa: E402

PFX = "q27v3-144dd6e1"
FIT = {"name": "fit129", "parts": {"c": "/data/q27/w129/slices/golden-fit129"}}
HEADS = "/data/q27/heads/donors/hd-{}.rad"
EMBS = "/data/q27/emb/emb-{}.rad"
ACT = "a8g128"


def fk(k): return f"{k:g}"
def lv(k): return f"{PFX}-k{fk(k)}-i8"


def main(specs129, out):
    T = MN.trunk_names(); lines = []

    def line(tag, levels, head, emb, meta):
        donors = {}
        if head: donors[MN.HEAD] = HEADS.format(head)
        if emb: donors[MN.EMB] = EMBS.format(emb)
        mx = {"base": "V2-3.00", "levels": levels, "act": ACT}
        if donors: mx["donors"] = donors
        lines.append({"tag": f"w143-{tag}", "mix": mx, "slices": [FIT],
                      "w143": {**meta, "head": head or "base", "emb": emb or "base"}})

    def grp(base, donor, sw):
        a = {w: lv(base) for w in T}
        for w in sw: a[w] = lv(donor)
        return a
    for k in (0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25):                       # A1
        line(f"a1-u-k{fk(k)}-hu1.5-e2", grp(k, k, []), "u1.5", "e2", {"block": "A1", "kind": "U", "base": k, "donor": None, "swapped": 0})
    for g in MN.GROUPS:                                                         # A2
        for half, (l0, l1) in (("lo", (0, 31)), ("hi", (32, 63))):
            sw = [w for w in T if MN.group_of(w) == g and l0 <= MN.layer_of(w) <= l1]
            line(f"a2-g1-{g}-{half}-k0.625", grp(1.0, 0.625, sw), "u1.5", "e2",
                 {"block": "A2", "kind": "G", "base": 1.0, "donor": 0.625, "group": g, "layers": [l0, l1], "swapped": len(sw)})
    S = [json.loads(l) for l in open(specs129)]
    for s in S:                                                                 # C1, C2
        m = s["w129"]
        if m["kind"] == "U": blk = "C1"
        elif m["kind"] == "G" and (m["base"], m["donor"]) in ((2.5, 1.5), (4.0, 3.0)): blk = "C2"
        else: continue
        line(f"{blk.lower()}-" + s["tag"][len("w129-"):], dict(s["mix"]["levels"]), None, None,
             {"block": blk, "kind": m["kind"], "base": m["base"], "donor": m["donor"], "group": m.get("group"),
              "layers": m.get("layers"), "swapped": len(m["swapped"]), "src": s["tag"]})
    line("b-u-k7.5-hu7-e5", grp(7.5, 7.5, []), "u7", "e5", {"block": "B", "kind": "U", "base": 7.5, "donor": None, "swapped": 0})
    line("b-u-k7-hu7-e5", grp(7.0, 7.0, []), "u7", "e5", {"block": "B", "kind": "U", "base": 7.0, "donor": None, "swapped": 0})
    for g in ("ffn_gu", "ffn_down"):
        sw = [w for w in T if MN.group_of(w) == g]
        line(f"b-g7-{g}-k7.5-hu7-e5", grp(7.0, 7.5, sw), "u7", "e5",
             {"block": "B", "kind": "G", "base": 7.0, "donor": 7.5, "group": g, "layers": [0, 63], "swapped": len(sw)})
    n = collections.Counter(l["w143"]["block"] for l in lines)
    assert n == {"A1": 7, "A2": 12, "C1": 20, "C2": 24, "B": 4}, n
    assert len({l["tag"] for l in lines}) == len(lines)
    with open(out, "w") as f:
        for l in lines: f.write(json.dumps(l) + "\n")
    print(f"{out}: {len(lines)} A8 mixes {dict(n)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
