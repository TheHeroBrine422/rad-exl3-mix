#!/usr/bin/env python3
"""stats239.py RUN_DIR [FROM TO] -- w239: per main step of a finals run copy, train_kl and the cards' memory (rank 0: run.log / orig-run.log =
cards 0, 1; rank 2: run-r2.log / orig-run-r2.log = cards 2, 3), new (w239 trainer) vs orig (the queue run before the crash). Prints one line a step
and the window peaks; the train_kl continuity check (new == orig at every step both logged, the last orig attempt's value)."""
import json, os, sys


def steps(path):
    out = {}
    if not os.path.exists(path): return out
    for ln in open(path):
        i = ln.find("{")
        if i < 0 or '"what": "main"' not in ln: continue
        try: z = json.loads(ln[i:])
        except ValueError: continue
        out[z["step"]] = z                                       # a resumed attempt's repeat overwrites: the last attempt's value
    return out


d = sys.argv[1]; lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 10**9)
runs = {k: (steps(f"{d}/{k}run.log"), steps(f"{d}/{k}run-r2.log")) for k in ("", "orig-")}
peak = {}
same = []; nb = 0
print("step  kl_new  kl_orig  | new res_peak c0 c1 c2 c3 / free min | orig res_peak c0 c1 c2 c3 / free min")
for s in sorted(set(runs[""][0]) | set(runs["orig-"][0])):
    if not lo <= s <= hi: continue
    row = [f"{s:4d}"]
    for k in ("", "orig-"):
        a, b = runs[k][0].get(s), runs[k][1].get(s)
        row.append(f"{a['train_kl']:.6f}" if a else "   -    ")
    for k in ("", "orig-"):
        a, b = runs[k][0].get(s), runs[k][1].get(s)
        rp = []; fr = []
        for z in (a, b):
            for dv in ("cuda:0", "cuda:1"):
                m = (z or {}).get("mem", {}).get(dv)
                rp.append(m["res_peak"] if m else float("nan")); fr.append(m["free"] if m else float("nan"))
        peak.setdefault(k, [0.0] * 4)
        peak[k] = [max(p, x) if x == x else p for p, x in zip(peak[k], rp)]
        row.append("| " + " ".join(f"{x:5.2f}" for x in rp) + f" / {min((x for x in fr if x == x), default=float('nan')):5.2f}")
    a, o = runs[""][0].get(s), runs["orig-"][0].get(s)
    if a and o: nb += 1; same.append(a["train_kl"] == o["train_kl"])
    print("  ".join(row))
print(f"window peaks res_peak (cards 0-3): new {peak.get('', '-')}  orig {peak.get('orig-', '-')}")
print(f"train_kl continuity: {sum(same)} / {nb} steps logged by both runs bit-equal")
