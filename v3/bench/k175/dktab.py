#!/usr/bin/env python3
"""dktab.py RESDIR BEFORE AFTER "RATES" -- markdown table of dk.sh's decode bench: per rate, every shape's us (mean over
rounds of the medians) before -> after, the ratio, the 48 : 16 layer mean and the head's code read rate (GB/s).
(w137, fractional-K decode)"""
import csv, glob, re, sys
from collections import defaultdict

res, b0, b1, rates = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split()
GDN = ["gdn_qkv", "gdn_z", "ssm_out", "gate_up", "down"]
ATT = ["attn_qg", "attn_k", "attn_v", "attn_o", "gate_up", "down"]
SH = ["gate_up", "down", "gdn_qkv", "gdn_z", "attn_qg", "attn_k", "attn_v", "attn_o", "ssm_out", "head"]
T = defaultdict(list); NK = {}
for f in glob.glob(f"{res}/r*-*-k*.csv"):
    m = re.match(r"r(\d+)-(.+)-k([\d.]+)\.csv$", f.split("/")[-1])
    for d in csv.DictReader(open(f)):
        T[(m.group(2), m.group(3), d["shape"])].append(float(d["us_median"])); NK[d["shape"]] = (int(d["N"]), int(d["K"]))
g = lambda b, k, s: sum(T[(b, k, s)]) / len(T[(b, k, s)])
lay = lambda b, k: (48 * sum(g(b, k, s) for s in GDN) + 16 * sum(g(b, k, s) for s in ATT)) / 64
print("| K | " + " | ".join(SH) + " | layer (48 : 16) | head GB/s |")
print("|---" * (len(SH) + 3) + "|")
for k in rates:
    hb = NK["head"][0] * NK["head"][1] * float(k) / 8 / 1e3
    cells = [f"{g(b0, k, s):.1f} → {g(b1, k, s):.1f} (×{g(b1, k, s) / g(b0, k, s):.2f})" for s in SH]
    print(f"| {k} | " + " | ".join(cells) +
          f" | {lay(b0, k):.1f} → {lay(b1, k):.1f} (×{lay(b1, k) / lay(b0, k):.3f}) | {hb / g(b0, k, 'head'):.0f} → {hb / g(b1, k, 'head'):.0f} |")
