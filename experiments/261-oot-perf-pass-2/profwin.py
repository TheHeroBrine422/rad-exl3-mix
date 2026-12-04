#!/usr/bin/env python3
"""profwin.py TAG [EVERY] -- w261, runs on box2 in /data/q27/w261 (python3 -I): cut a --profile-ops server log into per-unit windows.
radiance prints a cumulative per-op table every RADIANCE_PROFILE_EVERY steps (EVERY, default 8 here) and at shutdown; bench61.py --prof
records the table count before / after each unit ("tab"). For each timed unit of res/TAG.jsonl:
  decode / batch units: the unit's last two tables (EVERY pure decode steps at the end of the unit)        -> window "dec"
  units with a prompt of >= 2 EVERY chunks: the tables inside the prefill (first .. floor(chunks / EVERY) - 1) -> window "pf"
Each window, per rank: by op kind and by exl3i / moe shape (rates pooled): calls, total ms. Output res/TAG.prof.json (the log can go)."""
import json, re, sys
from collections import defaultdict
tag = sys.argv[1]; every = int(sys.argv[2]) if len(sys.argv) > 2 else 8
R = "res/"
tabs = defaultdict(list); cur = None
with open(R + tag + ".serve.log", errors="replace") as f:
    for l in f:
        if l.startswith("per-op timing, rank "):
            rk = int(l.split("rank ")[1].split(".")[0]); cur = {}; tabs[rk].append(cur); continue
        if cur is None: continue
        if l.lstrip().startswith("total"): cur = None; continue
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\w+)\s+(\S+)\s+([\d.]+|-)\s+(\S+)\s*(.*)", l)
        if m: cur[(m[7], m[8].rstrip())] = (int(m[1]), float(m[2]), float(m[6]) if m[6] != "-" else 0.0)
def win(T, i, j):
    A, B = T[i], T[j]
    kind, shape = defaultdict(lambda: [0, 0.0, 0.0]), defaultdict(lambda: [0, 0.0])
    for k, (c, ms, wt) in B.items():
        c0, ms0, wt0 = A.get(k, (0, 0.0, 0.0)); dc, dm = c - c0, ms - ms0
        if dc <= 0: continue
        op, geo = k
        kind[op][0] += dc; kind[op][1] += dm; kind[op][2] += wt * c - wt0 * c0
        if op.startswith("exl3i") or op.startswith("moe"):
            g = re.sub(r"(rate|dtype)=[\d.]+\s*", "", geo); g = re.sub(r"\s*#\d+\s+\S+\s*$", "", g); g = re.sub(r"\s*aq_plane=\d+", "", g)
            r = re.search(r"(?:rate|dtype)=([\d.]+)", geo)
            shape[op + " " + g][0] += dc; shape[op + " " + g][1] += dm
    return {"tables": [i, j], "kind": {k: [v[0], round(v[1], 3), round(v[2] / 1e3, 3)] for k, v in kind.items()}, "shape": {k: [v[0], round(v[1], 3)] for k, v in shape.items()}}
out = []
for l in open(R + tag + ".jsonl"):
    r = json.loads(l)
    if r.get("warmup") or not r.get("tab") or r["tab"][0] is None: continue
    tb, ta = r["tab"]
    u = {"kind": r["kind"], "ctx": r["ctx"], "batch": r["batch"], "step_ms": r.get("srv_ms_per_decode_step"), "tok_step": r.get("srv_tokens_per_decode_step"),
         "prefill_tok_s": r.get("prefill_tok_s"), "prompt_tokens": r.get("prompt_tokens"), "tab": r["tab"], "win": {}}
    for rk, T in sorted(tabs.items()):
        w = {}
        if r["kind"] in ("decode", "batch", "decc") and ta - 2 >= tb and ta - 1 < len(T): w["dec"] = win(T, ta - 2, ta - 1)
        ch = -(-(r.get("prompt_tokens") or 0) // 2048)
        if ch >= 2 * every and tb + ch // every - 1 < len(T): w["pf"] = win(T, tb, tb + ch // every - 1)
        elif r["kind"] == "prefill" and tb >= 1 and ta - 1 < len(T) and ta > tb: w["pf"] = win(T, tb - 1, ta - 1)
        u["win"][str(rk)] = w
    out.append(u)
json.dump({"tag": tag, "every": every, "n_tables": {str(k): len(v) for k, v in tabs.items()}, "units": out}, open(R + tag + ".prof.json", "w"))
print(tag, {k: len(v) for k, v in tabs.items()}, [(u["kind"], u["ctx"], u["batch"], list(u["win"]["0"])) for u in out])
