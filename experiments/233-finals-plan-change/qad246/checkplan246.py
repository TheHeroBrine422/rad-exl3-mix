#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""checkplan246.py PLAN236_SPEC SPEC246 PLAN246 SUMMARY236 OUT -- box2 CPU gate for the real finals plan.

Run from /data/q27/w236 (the spec's relative `inv/...` ids resolve there), under the queue's qenv.sh (box2):
  $PY experiments/233-finals-plan-change/qad246/checkplan246.py /data/q27/w236/spec236.json inv/spec246.json out/plan246.json \
       inv/plan236-summary.json out/cpu-gate.json
Checks: same sources / ids / exclusions / shares / budget as w236 (only starts + max_deep_per_rank differ), no
judge / verify / fixed-eval docs, single epoch, all 8 traces end by the budget step, <= 1 deep stream per rank,
deep rows and source shares within the approved tolerances, and qad220 build_data --plan231 reproduces the
plan's items and steps. Writes a small JSON gate result."""
import importlib.util, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools", "qad", "qad181")); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools", "qad", "qad231")); sys.path.insert(0, HERE)
import data181 as D                                      # noqa: E402
import plan246 as PL                                     # noqa: E402

spec236, spec246, planp, refsump, outp = sys.argv[1:6]
S236, S246, P = json.load(open(spec236)), json.load(open(spec246)), json.load(open(planp))
rs, sm = json.load(open(refsump)), P["summary"]
P236, P246 = S236["sources"], S246["sources"]
fails = []
def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)
    if not ok: fails.append(name)

def same_source(nm):
    a, b = dict(P236[nm]), dict(P246[nm]); a.pop("starts", None); b.pop("starts", None)
    return a == b

check("same inventory: all sources identical except the deep starts", all(same_source(k) for k in P236) and set(P236) == set(P246))
check("same budget, shares, share_windows, bounds, exclusions, fixed_eval", all(S236.get(k) == S246.get(k) for k in
      ("V", "Q", "ranks", "seed", "margin", "max_carried_tokens", "long_tokens", "max_long", "trace_hold", "state_budget_gb",
       "deep_first", "exclude_calib", "fixed_eval", "budget_rows", "share_windows", "phases_rows")))
check("only the approved scheduling constraint was added", S246.get("max_deep_per_rank") == 1 and "max_deep_per_rank" not in S236)

base = os.path.dirname(os.path.abspath(spec236))
ld = lambda f: set(int(x) for x in json.load(open(f if os.path.isabs(f) else os.path.join(base, f))))
xcl = ld(S246["exclude_calib"][0]) | ld(S246["exclude_calib"][1])
items = [tuple(x) for x in P["items"]]
BR = {int(k): v for k, v in P.get("branch", {}).items()}
keys = [(nm, i) for k, (nm, i, _, _) in enumerate(items) if BR.get(k, [""])[0] != "hist"]
check("single epoch: no document twice (branch history pieces aside)", len(keys) == len(set(keys)))
check("no judge / verify_v31 / near-duplicate calib doc", not any(nm == "calib" and i in xcl for nm, i, _, _ in items))
calib_golden = P246["calib"]["dir"]
fes = set(PL.fixed_eval_docs(S246["fixed_eval"], D.Gold(calib_golden, "calib")))
check("no qad220 fixed-eval calib doc", not any(nm == "calib" and i in fes for nm, i, _, _ in items))
check("all 8 traces start and end before the budget step", len(sm["trace_starts"]) == 8 and sm["trace_ends_by_last"] and sm["last"] <= 1183,
      f"last {sm['last']}, starts {[t[4] for t in sm['trace_starts']]}")
steps = D.plan([(0, x[1], x[2], x[3]) for x in items], None, int(P["V"]), int(P["Q"]), queues=P["queues"],
               starts={k: v[1] for k, v in BR.items() if v[1]})
trace_items = {k for k, x in enumerate(items) if tuple(x[:3]) in {(t[0], t[1], t[2]) for t in sm["trace_starts"]}}
dr = np.zeros((len(steps), int(P["ranks"])), int)
for k, st in enumerate(steps):
    for s, segs in enumerate(st):
        for (it_, _, _) in segs:
            if it_ in trace_items: dr[k, s % int(P["ranks"])] += 1
max_per, max_total = int(dr[:sm["last"]].max()), int(dr[:sm["last"]].sum(1).max())
check("max_deep_per_rank == 1 and max_deep_total <= 2", max_per == 1 and max_total <= 2, f"{max_per} / {max_total}")
ph = sm["rows_by_phase"]; deep_rows = sum(sum(ph[k]) for k in ("xgdeep", "calibdeep"))
check("the same 950,486 deep gen rows", deep_rows == 950486, str(deep_rows))
sh = sm["share_rows"]; dev = max(abs(sh[k] - rs["share_rows"][k]) for k in rs["share_rows"])
check("source shares within 0.5 pp of w236", dev <= 0.005, f"max dev {dev:.4f}; {sh}")
rows = sm["rows_to_last"]
check("rows_to_last within 0.01 % of w236", abs(rows - rs["rows_to_last"]) / rs["rows_to_last"] < 1e-4,
      f"{rows} vs {rs['rows_to_last']}")
check("carried state below the w236 smoke peak", sm["carried_gib_per_rank"]["max"] <= rs["carried_gib_per_rank"]["max"],
      f"{sm['carried_gib_per_rank']['max']} vs {rs['carried_gib_per_rank']['max']} GiB")
# qad220's own build_data on the plan
sp = importlib.util.spec_from_file_location("q220", os.environ["TRAINER"]); Q = importlib.util.module_from_spec(sp); sp.loader.exec_module(Q)
q = lambda k: os.environ[k]
a = Q.parser().parse_args([os.path.join(os.environ.get("OUT", "/data/q27/w246/out"), "cpu-check"), "--model", "-", "--level", "-",
                           "--chunks", "@" + q("CHUNKS"), "--calib", q("CALIB"), "--pools", q("IN") + "/pools214.json", "--pool", "train214",
                           "--genmask", q("IN") + "/genmask", "--V", "24", "--Q", "1024", "--budgets", "14.8e6", "--fixed-eval", "20000",
                           "--plan231", os.path.abspath(planp)])
os.makedirs(a.out, exist_ok=True)
class D1:
    rank, world = 0, 2
    def barrier(self): pass
B = Q.build_data(a, D1(), print)
same_items = [(B["C"].g[gi].name, i, n, nr) for gi, i, n, nr in B["C"].items] == items
check("qad220 build_data --plan231 reproduces the items and every step", same_items and B["steps"] == steps and B["last"] == sm["last"],
      f"{len(B['steps'])} steps, last {B['last']}")
result = {"fails": fails, "last": sm["last"], "rows": rows, "shares": sh, "max_share_dev": round(dev, 5),
          "deep_rows": deep_rows, "deep_rows_by_phase": {"xgdeep": ph["xgdeep"], "calibdeep": ph["calibdeep"]},
          "max_deep_per_rank": max_per, "max_deep_total": max_total,
          "trace_band_phase": sm["trace_rows_by_depth_band_64k_and_phase"], "carried_gib_max": sm["carried_gib_per_rank"]["max"],
          "build_data_steps": len(B["steps"]), "build_data_last": B["last"], "trainer": q("TRAINER"), "plan_sha256": subprocess.check_output(["sha256sum", planp], text=True).split()[0]}
json.dump(result, open(outp + ".part", "w"), indent=1); os.replace(outp + ".part", outp)
print("\n" + ("ALL PASS" if not fails else f"FAILED: {fails}"))
sys.exit(1 if fails else 0)
