#!/usr/bin/env python3
"""profshow.py TAG [TAG2] [--top N] [--rank R] [--shapes] -- w261: pull res/TAG.prof.json (profwin.py's per-unit windows) from box2 into
data/w261/prof/ and print, per unit and window (dec = decode steps at the end of the unit, pf = inside its prefill): ms per step by op kind
(share of the window; `wait` = the lane's idle time before the op's launches, in no op's time), and with --shapes the exl3i / moe ops by shape
(us / call). With TAG2: the same windows side by side and TAG2 / TAG ratios (per call)."""
import json, os, subprocess, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/w261/prof"); os.makedirs(D, exist_ok=True)
av = sys.argv[1:]; top = 14; rank = "0"; shapes = False; tags = []
i = 0
while i < len(av):
    if av[i] == "--top": top = int(av[i + 1]); i += 2
    elif av[i] == "--rank": rank = av[i + 1]; i += 2
    elif av[i] == "--shapes": shapes = True; i += 1
    else: tags.append(av[i]); i += 1
def load(t):
    p = f"{D}/{t}.prof.json"
    if not os.path.exists(p):
        b = subprocess.run(["/workspace/rad-local/bin/ssh-box2.sh", f"cat /data/q27/w261/res/{t}.prof.json"], capture_output=True).stdout
        if not b: sys.exit(f"no {t}.prof.json")
        open(p, "wb").write(b)
    return json.load(open(p))
P = [load(t) for t in tags]
def steps(u, w, every):  # the window's step count: (tables apart) x every
    return (w["tables"][1] - w["tables"][0]) * every
for ui, u in enumerate(P[0]["units"]):
    for wn in ("pf", "dec"):
        w = u["win"].get(rank, {}).get(wn)
        if not w: continue
        n = steps(u, w, P[0]["every"]); tot = sum(v[1] for v in w["kind"].values()); wait = sum(v[2] for v in w["kind"].values())
        w2 = None
        if len(P) > 1 and ui < len(P[1]["units"]): w2 = P[1]["units"][ui]["win"].get(rank, {}).get(wn)
        hdr = f"== {tags[0]} | {u['kind']} ctx {u['ctx']} b{u['batch']} | window {wn} ({n} steps, rank {rank}): {tot / n:.2f} ms/step in ops + {wait / n:.2f} wait"
        if wn == "dec" and u.get("step_ms"): hdr += f" (unit's step {u['step_ms']:.2f} ms, {u.get('tok_step') or 0:.2f} tok/step)"
        if w2: n2 = steps(P[1]['units'][ui], w2, P[1]['every']); tot2 = sum(v[1] for v in w2['kind'].values()); hdr += f" || {tags[1]}: {tot2 / n2:.2f} ms/step"
        print(hdr)
        for k, v in sorted(w["kind"].items(), key=lambda kv: -kv[1][1])[:top]:
            s = f"  {k[:34]:34s} {v[0] / n:8.1f} calls/step {v[1] / n:8.3f} ms/step {1e3 * v[1] / v[0]:9.1f} us/call {100 * v[1] / tot:5.1f}%"
            if w2 and k in w2["kind"]:
                x = w2["kind"][k]; s += f" || {x[1] / n2:8.3f} ms/step {1e3 * x[1] / x[0]:9.1f} us/call x{(x[1] / x[0]) / (v[1] / v[0]):.3f}"
            print(s)
        if shapes:
            for k, v in sorted(w["shape"].items(), key=lambda kv: -kv[1][1])[:top]:
                s = f"    {k[:86]:86s} {v[0] / n:6.1f}/step {1e3 * v[1] / v[0]:9.1f} us {100 * v[1] / tot:5.1f}%"
                if w2 and k in w2["shape"]:
                    x = w2["shape"][k]; s += f" || {1e3 * x[1] / x[0]:9.1f} us x{(x[1] / x[0]) / (v[1] / v[0]):.3f}"
                print(s)
