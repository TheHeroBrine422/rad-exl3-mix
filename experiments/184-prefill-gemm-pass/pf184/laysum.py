#!/usr/bin/env python3
"""laysum.py CSV... -- bench_gemmus CSVs: the decoder layer (48 GDN : 16 attention; GDN = qkv z ssm_out gate_up down,
attention = qg k v o gate_up down) a row, IQR's head-fed k<n>h rows counted under k<n>. (#184, w160)"""
import csv, sys
from collections import defaultdict
G = ["gdn_qkv", "gdn_z", "ssm_out", "ffn_gate_up", "down"]
for f in sys.argv[1:]:
    R = defaultdict(dict)
    for r in csv.DictReader(open(f)):
        row = r["row"][:-1] if r["row"].endswith("h") else r["row"]
        R[row][r["shape"]] = float(r["us_median"])
    print(f)
    for row, d in sorted(R.items()):
        g = ["gdn_qkv", "gdn_z", "ssm_out", "gate_up", "down"]; a = ["attn_qg", "attn_k", "attn_v", "attn_o", "gate_up", "down"]
        if all(k in d for k in g + a):
            gs, as_ = sum(d[k] for k in g), sum(d[k] for k in a)
            print(f"  {row:16s} GDN {gs:8.1f}  attention {as_:8.1f}  mean {(48*gs+16*as_)/64:8.1f}")
