#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkspec246.py SPEC236 REF_PLAN OUT [--gap N] [--budget-step N] -- w246: the V3.1 finals spec with <= 1 deep
trace per DP rank. Everything except the deep starts and `max_deep_per_rank` is copied from the w236 spec
(same inventory, exclusions, shares / share_windows, bounds and budget). Trace lengths come from the reference
plan's `trace_starts` [(golden, doc, tokens, ...)] in source order (xg's 2 short traces, then calib's 6 long).

The 8 traces are assigned alternately to the 2 ranks (3 long + 1 short each). Each rank's next trace starts
`gap` steps after its previous one ends, both ranks start at step 0, and the starts list is kept non-decreasing
(plan231 sorts the given starts but keeps the traces' source order). The resulting last trace end must be before
the budget step; otherwise the builder fails instead of silently dropping a trace."""
import json, math, os, sys

a = sys.argv[1:]
sp, ref, outp = a[:3]
opt = lambda k, d: int(a[a.index(k) + 1]) if k in a else d
gap, last = opt("--gap", 100), opt("--budget-step", 1183)
spec = json.load(open(sp)); plan = json.load(open(ref))
# the reference plan's trace_starts is in the same admission (pend) order the starts list will use
base = os.path.dirname(os.path.abspath(sp))
order, lens, spec_ids = [], {}, set()
for nm, s in spec["sources"].items():
    if s.get("deep"):
        ids = s["ids"]
        if isinstance(ids, str): ids = json.load(open(ids if os.path.isabs(ids) else os.path.join(base, ids)))
        spec_ids |= {(s["golden"], int(i)) for i in ids}
for golden, doc, tokens, _, _ in plan["summary"]["trace_starts"]:
    k = (golden, int(doc)); order.append(k); lens[k] = int(tokens)
assert all(k in spec_ids for k in order), "a reference trace is not in this spec's deep sources"
assert len(order) == 8 and len(set(order)) == 8, f"expected 8 distinct traces, got {order}"
dur = [math.ceil(lens[k] / int(spec["Q"])) for k in order]
starts, ends, by_rank = [], [], [0, 0]
for j, d in enumerate(dur):
    r = j % int(spec["ranks"])
    st = max(starts[-1] if starts else 0, by_rank[r] + (gap if by_rank[r] else 0))
    by_rank[r] = st + d
    starts.append(st); ends.append(st + d - 1)
assert max(ends) < last, f"last trace ends at {max(ends)} >= the budget step {last}: lower --gap"
spec["max_deep_per_rank"] = 1
for nm, s in spec["sources"].items():
    if s.get("deep"): s["starts"] = starts
json.dump(spec, open(outp + ".part", "w"), indent=1); os.replace(outp + ".part", outp)
print(json.dumps({"starts": starts, "durations": dur, "ends": ends, "budget_step": last,
                  "per_rank": {"rank0": [starts[j] for j in range(0, 8, 2)], "rank1": [starts[j] for j in range(1, 8, 2)]}}, indent=1))
