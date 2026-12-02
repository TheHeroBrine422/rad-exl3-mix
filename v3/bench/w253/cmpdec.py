#!/usr/bin/env python3
"""cmpdec.py A.regress.json B.regress.json -- greedy decode agreement of two builds (regress53.py `dec` probes): per prompt the length of the
common token prefix, whether the full text is identical, and over the common prefix the max |d logprob| of the chosen token."""
import json, sys
A, B = (json.load(open(p)) for p in sys.argv[1:3])
tot = same = 0; mx = 0.0
for a, b in zip(A["dec"], B["dec"]):
    n = 0
    for x, y in zip(a["tokens"], b["tokens"]):
        if x[0] != y[0]: break
        n += 1; mx = max(mx, abs((x[1] or 0) - (y[1] or 0)))
    full = len(a["tokens"]) == len(b["tokens"]) == n
    tot += 1; same += full
    print(f"  prompt {a['prompt'][:40]!r}: {n} / {len(a['tokens'])} vs {len(b['tokens'])} tokens common prefix, identical text: {a['text'] == b['text']}")
print(json.dumps({"a": A["tag"], "b": B["tag"], "prompts": tot, "identical": same, "max_abs_dlogprob_common_prefix": mx}))
