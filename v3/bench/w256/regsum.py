#!/usr/bin/env python3
"""regsum.py A.regress.json B.regress.json -- w256: the regress53 probes of two builds side by side: greedy decode probes (common
token prefix, identical text, max |d logprob| over the common prefix: cmpdec.py's), the fixed text reply (identical?), DFlash2
acceptance / tokens per step on the fixed probe, the image reply (names red / blue), the needles (found, prompt tokens)."""
import json, sys
A, B = (json.load(open(p)) for p in sys.argv[1:3])
same = 0; mx = 0.0
for a, b in zip(A["dec"], B["dec"]):
    n = 0
    for x, y in zip(a["tokens"], b["tokens"]):
        if x[0] != y[0]: break
        n += 1; mx = max(mx, abs((x[1] or 0) - (y[1] or 0)))
    same += a["text"] == b["text"]
    print(f"  dec {a['prompt'][:36]!r}: common prefix {n} / {len(a['tokens'])}, identical text {a['text'] == b['text']}")
print(f"dec: {same} / {len(A['dec'])} identical, max |d logprob| on the common prefix {mx:.3g}")
ta, tb = A["text"], B["text"]
print(f"text reply identical: {ta['reply300'] == tb['reply300']}; accept {ta.get('accept_rate')} vs {tb.get('accept_rate')}; "
      f"tokens/step {ta.get('tokens_per_step')} vs {tb.get('tokens_per_step')}")
ia, ib = A["image"], B["image"]
print(f"image: red / blue named {ia['names_red']}/{ia['names_blue']} vs {ib['names_red']}/{ib['names_blue']}; identical reply {ia['reply'] == ib['reply']}")
for na, nb in zip(A["needle"], B["needle"]):
    print(f"needle {na['ctx']}: prompt {na['prompt_tokens']} found {na['found']} vs {nb['found']}")
