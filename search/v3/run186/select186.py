#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""select186.py CLASSIFY-ALL.jsonl POOLS.json OUT.json -- the diagnostic golden's document list (#186), v2 after the
lead's note (11-14): mostly non-Latin, every non-Latin script found in t183 and the search goldens, plus the six
non-Latin ver3-8k documents, plus an English control.

Rules (fixed before any score was read):
  N  non-Latin script: letters in a non-LATIN script >= 50% of the letters, at least 50 letters. Every unique document
     (sha1 of its tokens) of golden-ver3-8k, golden-t183 and the search goldens golden-s171a..d, golden-s173a..f
     (combined calib + xcorp parts). A document shared by several goldens is taken once, from the first golden in
     the order ver3-8k, t183, s173a..f, s171a..d.
  E  English control: 10 prose documents from golden-ver3-8k, latin >= 0.98, nonlatin < 0.02, 1,000-8,193 tokens,
     prose sources only (no code, no chat), drawn with random.Random(186).
Not in the golden (kept for reporting only): Latin-script non-English documents (fineweb2-hq/<lang>_Latn) and mixed
chats (10-50% non-Latin letters). Pool of each calib document = pools-v3.json pool[orig] (read-only pool file)."""
import collections, json, random, sys

R = [json.loads(l) for l in open(sys.argv[1])]
pool = json.load(open(sys.argv[2]))["pool"]
ORDER = ["golden-ver3-8k", "golden-t183", "golden-s173a", "golden-s173b", "golden-s173c", "golden-s173d", "golden-s173e",
         "golden-s173f", "golden-s171a", "golden-s171b", "golden-s171c", "golden-s171d"]
rank = {g: i for i, g in enumerate(ORDER)}
PROSE = {"fineweb-edu", "pg19", "peS2o", "wikimedia", "libretexts", "pubmed", "doab", "caselaw", "stackexchange",
         "finemath-4plus", "smoltalk2/everyday", "wikipedia/en"}
R.sort(key=lambda r: (rank[r["golden"]], r["idx"]))
seen, N = set(), []
for r in R:
    if r["nonlatin"] >= 0.5 and r["letters"] >= 50 and r["hash"] not in seen:
        seen.add(r["hash"]); N.append(r)
cand = [r for r in R if r["golden"] == "golden-ver3-8k" and r["latin"] >= 0.98 and r["nonlatin"] < 0.02
        and r["source"] in PROSE and 1000 <= r["tokens"] <= 8193]
rng = random.Random(186)
E = sorted(rng.sample(sorted(cand, key=lambda r: r["idx"]), 10), key=lambda r: r["idx"])
docs = []
for tag, rs in (("N", N), ("E", E)):
    for r in rs:
        calib = r["golden"] == "golden-ver3-8k" or r["part"] == "c"
        docs.append({"set": tag, "script": r["script"] if tag == "N" else "LATIN", "golden": r["golden"],
                     "dir": "/data/q27/goldens/golden-ver3-8k" if r["golden"] == "golden-ver3-8k"
                     else f"/data/q27/w131/slices/{r['golden']}",
                     "part": r["part"], "idx": r["idx"], "orig": r["orig"] if calib else None,
                     "xorig": None if calib else r["orig"], "source": r["source"], "tokens": r["tokens"],
                     "nonlatin": r["nonlatin"], "calib": calib, "pool": pool[r["orig"]] if calib else None,
                     "hash": r["hash"]})
out = {"rule": "N: unique non-Latin docs (>=50% non-LATIN letters, >=50 letters) of ver3-8k, t183, s173a-f, s171a-d; "
               "E: 10 seeded (186) English prose ver3-8k docs",
       "not_selected": {"mixed_10_50pct_rows": sum(1 for r in R if 0.10 <= r["nonlatin"] < 0.5),
                        "latin_nonenglish_rows": sum(1 for r in R if str(r["source"]).startswith("fineweb2-hq/")
                                                     and str(r["source"]).endswith("_Latn") and r["nonlatin"] < 0.5
                                                     and r["source"] != "fineweb2-hq/eng_Latn")},
       "docs": docs}
json.dump(out, open(sys.argv[3], "w"), indent=1, ensure_ascii=False)
print("N", sum(1 for d in docs if d["set"] == "N"), "docs", sum(d["tokens"] for d in docs if d["set"] == "N"), "tokens")
print("E", sum(1 for d in docs if d["set"] == "E"), "docs", sum(d["tokens"] for d in docs if d["set"] == "E"), "tokens")
print("per script", sorted(collections.Counter(d["script"] for d in docs if d["set"] == "N").items(), key=lambda x: -x[1]))
print("calib docs", sum(1 for d in docs if d["calib"]), "pools", collections.Counter(d["pool"] for d in docs if d["calib"]))
print("parents", collections.Counter(d["golden"] for d in docs))
print("total tokens", sum(d["tokens"] for d in docs), "docs", len(docs))
