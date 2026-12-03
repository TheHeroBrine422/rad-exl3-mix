#!/usr/bin/env python3
"""pick.py REF OUT TESTSET[,TESTSET...] [MINQ]: the smallest check subset for runcheck.py.

Takes the request with the shortest state whose questions are all in REF and that has at least MINQ (default 3)
questions; writes it as a one-request test set to OUT.
"""
import json
import sys

ref = json.load(open(sys.argv[1]))
out = sys.argv[2]
sets = sys.argv[3].split(",")
minq = int(sys.argv[4]) if len(sys.argv) > 4 else 3
best = None
for path in sets:
    for r in json.load(open(path)):
        if "images" in r or len(r["questions"]) < minq:
            continue
        if not all(f"{r['id']}/{k}" in ref for k in r["questions"]):
            continue
        if best is None or len(json.dumps(r["state"])) < best[0]:
            best = (len(json.dumps(r["state"])), r, path)
if best is None:
    sys.exit("no covered request with >= %d questions" % minq)
json.dump([best[1]], open(out, "w"))
print(best[2], best[1]["id"], len(best[1]["questions"]), "questions, state chars", best[0])
