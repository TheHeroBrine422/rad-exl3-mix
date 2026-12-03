#!/usr/bin/env python3
"""dksum.py RESDIR BUILD... -- dk.sh's decode GEMV bench summarised: per rate and build, mean over rounds of the median
us per shape, the layer mean (48 GDN : 16 attention, as bench_twopass), the head, and the effective code read rate
(weight bytes N K rate / 8 over the time) for the layer and the head; then each build's ratio to the first.
(w137, fractional-K decode)"""
import csv, glob, re, sys
from collections import defaultdict

res, builds = sys.argv[1], sys.argv[2:]
GDN = ["gdn_qkv", "gdn_z", "ssm_out", "gate_up", "down"]
ATT = ["attn_qg", "attn_k", "attn_v", "attn_o", "gate_up", "down"]
T = defaultdict(list)    # (build, rate, shape) -> [us]
NK = {}
for f in glob.glob(f"{res}/r*-*-k*.csv"):
    m = re.match(r"r(\d+)-(.+)-k([\d.]+)\.csv$", f.split("/")[-1])
    if not m or m.group(2) not in builds:
        continue
    for d in csv.DictReader(open(f)):
        T[(m.group(2), m.group(3), d["shape"])].append(float(d["us_median"]))
        NK[d["shape"]] = (int(d["N"]), int(d["K"]))
rates = sorted({k[1] for k in T}, key=float)
mean = lambda v: sum(v) / len(v)


def get(b, k, s):
    v = T.get((b, k, s))
    return mean(v) if v else float("nan")


def layer(b, k):
    g = sum(get(b, k, s) for s in GDN); a = sum(get(b, k, s) for s in ATT)
    return (48 * g + 16 * a) / 64


def lbytes(k):
    g = sum(NK[s][0] * NK[s][1] for s in GDN); a = sum(NK[s][0] * NK[s][1] for s in ATT)
    return (48 * g + 16 * a) / 64 * float(k) / 8


print(f"{'rate':>6s} {'build':>10s} {'n':>2s} {'layer us':>9s} {'GB/s':>6s} {'head us':>8s} {'GB/s':>6s}  " +
      " ".join(f"{s:>8s}" for s in ["gate_up", "down", "gdn_qkv", "gdn_z", "attn_qg", "attn_k", "attn_o"]))
for k in rates:
    for b in builds:
        n = len(T.get((b, k, "down"), []))
        if not n:
            continue
        L = layer(b, k); H = get(b, k, "head")
        hb = NK["head"][0] * NK["head"][1] * float(k) / 8 if "head" in NK else float("nan")
        print(f"{k:>6s} {b:>10s} {n:2d} {L:9.1f} {lbytes(k) / L / 1e3:6.0f} {H:8.1f} {hb / H / 1e3:6.0f}  " +
              " ".join(f"{get(b, k, s):8.1f}" for s in ["gate_up", "down", "gdn_qkv", "gdn_z", "attn_qg", "attn_k", "attn_o"]))
    if len(builds) > 1 and T.get((builds[0], k, "down")):
        for b in builds[1:]:
            if T.get((b, k, "down")):
                print(f"{'':>6s} {b + '/' + builds[0]:>10s}    x{layer(b, k) / layer(builds[0], k):.3f}  head x{get(b, k, 'head') / get(builds[0], k, 'head'):.3f}")
