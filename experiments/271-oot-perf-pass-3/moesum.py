#!/usr/bin/env python3
"""w271 moesum.py DIR TAG [REF] -- medians over the rounds of moebench.sh's outputs DIR/TAG-BUILD-VARIANT-MODE-rR.txt (test_moe --bench):
one row a (shape, tokens), the unchained gate_up / down us of every BUILD-VARIANT and its ratio to REF (BUILD-VARIANT, default the first)."""
import glob, os, re, statistics, sys
d, tag = sys.argv[1], sys.argv[2]
ref = sys.argv[3] if len(sys.argv) > 3 else None
data = {}   # (shape, M) -> variant -> [(gu, dn)]
order = []
for f in sorted(glob.glob(os.path.join(d, tag + "-*-r*.txt"))):
    m = re.match(re.escape(tag) + r"-(.+)-(\w+)-r(\d+)\.txt$", os.path.basename(f))
    if not m:
        continue
    var = m.group(1) + ":" + m.group(2)
    if var not in order:
        order.append(var)
    shape = None
    for line in open(f):
        if "| gu K" in line:
            shape = line.split("|")[0].strip()
        elif shape and re.match(r"\s*\d+\s+\d+\s+\d+\s+\|", line):
            p = line.split("|")
            M = int(p[0].split()[0])
            v = p[1].split()
            if v[0] != "n/a":
                data.setdefault((shape, M), {}).setdefault(var, []).append((float(v[0]), float(v[1])))
ref = (ref + ":" + order[0].split(":")[1]) if ref and ":" not in ref else (ref or order[0])
print("ref", ref, "| variants", order, "| us = median over rounds; ratio = variant / ref")
print("| shape | tokens | " + " | ".join(f"{v} gu / dn us" for v in order) + " | " + " | ".join(f"{v} / ref gu, dn" for v in order if v != ref) + " |")
for (shape, M), vs in data.items():
    if ref not in vs:
        continue
    med = {v: (statistics.median(x[0] for x in r), statistics.median(x[1] for x in r)) for v, r in vs.items()}
    row = f"| {shape} | {M} | " + " | ".join(f"{med[v][0]:.0f} / {med[v][1]:.0f}" if v in med else "-" for v in order)
    row += " | " + " | ".join(f"{med[v][0] / med[ref][0]:.3f}, {med[v][1] / med[ref][1]:.3f}" if v in med else "-" for v in order if v != ref)
    print(row + " |")
