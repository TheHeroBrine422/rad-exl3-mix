#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""testplan246.py -- w246: CPU gates for experiments/233-finals-plan-change/qad246/plan246.py's optional `max_deep_per_rank`.

On testplan231.py's synthetic goldens (no model): with the option off plan246 emits byte-identical plans to
plan231 (old plans unchanged); with max_deep_per_rank = 1 it still builds, data181.plan on its queues = the
simulation, qad220 build_data --plan231 reproduces its items / steps, single epoch, no judge / verify /
fixed-eval docs, all traces start and end by the budget step, and at most 1 deep stream per rank (<= 2 total).
trace_hold and share_windows keep working with the new constraint. Exit 0 = all pass."""
import importlib.util, json, os, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools", "qad", "qad181")); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools", "qad", "qad231"))
import data181 as D                                      # noqa: E402
import testplan231 as T                                  # noqa: E402
import plan231 as OLD                                    # noqa: E402

P246 = os.path.join(HERE, "plan246.py")
P231 = os.path.join(os.path.dirname(HERE), "qad231", "plan231.py")
Q220 = os.path.join(HERE, "..", "..", "..", "tools", "qad", "qad220", "qad220.py")


def build(planner, spec_path, plan_path, tsv=None):
    cmd = [sys.executable, planner, spec_path, plan_path]
    if tsv: cmd += ["--steps-tsv", tsv]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r


def deep_concurrency(P):
    """(max per rank, max total) from the actual per-stream segments (same method as qad236/sum236.py)"""
    items = P["items"]
    steps = D.plan([(0, x[1], x[2], x[3]) for x in items], None, int(P["V"]), int(P["Q"]),
                   queues=P["queues"], starts={k: v[1] for k, v in P.get("branch", {}).items() if v[1]})
    starts = {tuple(t[:3]) for t in P["summary"]["trace_starts"]}
    deep_items = {k for k, x in enumerate(items) if tuple(x[:3]) in starts}
    dr = np.zeros((len(steps), int(P["ranks"])), int)
    for k, st in enumerate(steps):
        for s, segs in enumerate(st):
            for (it, _, _) in segs:
                if it in deep_items: dr[k, s % int(P["ranks"])] += 1
    return int(dr.max()), int(dr.sum(1).max())


def main():
    t = tempfile.mkdtemp(); rg = np.random.default_rng(1)
    nc = 400; cl = rg.integers(2000, 20000, nc); T.golden(f"{t}/calib", cl, np.zeros(nc, int), 0.8, 1)
    pools = ["train214" if k % 5 == 0 else ["qad", "fit", "search", "verify"][k % 4] for k in range(nc)]
    json.dump({"pool": pools}, open(f"{t}/pools.json", "w"))
    judge = [k for k in range(nc) if k % 7 == 3]; json.dump(judge, open(f"{t}/judge.json", "w"))
    nt = 80; tl = rg.integers(8000, 40000, nt); gl = (tl * rg.uniform(0.25, 0.5, nt)).astype(int); T.golden(f"{t}/tset", tl, tl - gl, 1.0, 2)
    nx = 60; xl = rg.integers(10000, 40000, nx); T.golden(f"{t}/xgl", xl, np.zeros(nx, int), 1.0, 3)
    nd = 4; dl = rg.integers(60000, 80000, nd); T.golden(f"{t}/trd", dl, np.zeros(nd, int), 1.0, 4)
    T.sessions(f"{t}/tses", rg)
    T.golden(f"{t}/xcs", rg.integers(500, 3000, 20), np.zeros(20, int), 1.0, 5)
    os.makedirs(f"{t}/gm", exist_ok=True); os.link(f"{t}/xcs/gen.u8", f"{t}/gm/xcs.u8")
    fe = {"pools": f"{t}/pools.json", "pool": "train214", "seed": 2181, "rows": 20000, "len": 2048}
    spec = {"V": 8, "Q": 1024, "ranks": 2, "seed": 0, "budget_rows": 1e6, "margin": 0.02,
            "max_carried_tokens": 200000, "long_tokens": 16384, "max_long": 2,
            "phases_rows": [3e5], "exclude_calib": [f"{t}/judge.json"], "fixed_eval": fe, "deep_first": 5,
            "max_deep_per_rank": 1, "trace_hold": True,
            "sources": {"calib": {"golden": "calib", "dir": f"{t}/calib", "pools": f"{t}/pools.json", "pool": ["qad", "fit", "search", "train214"], "cap": 8192, "share": 0.45},
                        "teach": {"golden": "tset", "dir": f"{t}/tset", "share": 0.2},
                        "sess": {"golden": "tses", "dir": f"{t}/tses", "branch": True, "session_key": "session", "share": 0.15},
                        "long": {"golden": "xgl", "dir": f"{t}/xgl", "cap": 32768, "share": 0.2},
                        "traces": {"golden": "trd", "dir": f"{t}/trd", "deep": True, "starts": [0, 40, 80, 120]}}}
    json.dump(spec, open(f"{t}/spec.json", "w"))
    r = build(P246, f"{t}/spec.json", f"{t}/plan.json", f"{t}/steps.tsv")
    T.check("plan246 builds with max_deep_per_rank=1, trace_hold and share_windows", r.returncode == 0, r.stderr[-500:])
    if r.returncode: return T.finish()
    P = json.load(open(f"{t}/plan.json")); S = P["summary"]; items = P["items"]
    BR = {int(k): v for k, v in P.get("branch", {}).items()}
    per, tot = deep_concurrency(P)
    T.check("at most 1 active deep trace per rank, <= 2 total", per <= 1 and tot <= 2, f"max/rank {per}, max/total {tot}")
    keys = [(x[0], x[1]) for k, x in enumerate(items) if BR.get(k, [""])[0] != "hist"]
    T.check("single epoch: no document twice (session history pieces aside)", len(keys) == len(set(keys)))
    fed = set(OLD.fixed_eval_docs(fe, D.Gold(f"{t}/calib", "calib")))
    cal = {x[1] for x in items if x[0] == "calib"}
    T.check("no judge / verify / fixed-eval calib doc in the plan", not (cal & set(judge)) and not (cal & fed) and all(pools[i] != "verify" for i in cal))
    ts = S["trace_starts"]; ps = S["planned_starts"]
    T.check("all 4 traces start (at or after their planned step) and end by the budget step", len(ts) == 4 and all(x[4] >= p for x, p in zip(ts, ps)) and S["trace_ends_by_last"],
            f"planned {ps}, started {[(x[3], x[4]) for x in ts]}")
    ranks = {x[3] % 2 for x in ts}
    T.check("traces spread over both ranks", ranks == {0, 1}, f"ranks {sorted(ranks)}")
    T.check("carried bound held", S["forced_over_bound"] == 0 and S["carried_gib_per_rank"]["max"] <= spec["max_carried_tokens"] * 65536 / 2**30)
    sh = S["share_rows"]; mixed = {k: v for k, v in sh.items() if k != "traces"}; tm = sum(mixed.values())
    dev = max(abs(mixed[k] / tm - spec["sources"][k]["share"]) for k in mixed)
    T.check("source shares (rows, traces aside) within 3 points of the targets", dev < 0.03, f"{sh}")
    # the trainer's own build_data on the plan
    sp = importlib.util.spec_from_file_location("q220", Q220); Q = importlib.util.module_from_spec(sp); sp.loader.exec_module(Q)
    a = Q.parser().parse_args([f"{t}/run", "--model", "-", "--level", "-", "--chunks", f"{t}/xcs", "--genmask", f"{t}/gm", "--calib", f"{t}/calib",
                               "--pools", f"{t}/pools.json", "--pool", "train214", "--fixed-eval", "20000", "--V", "8", "--Q", "1024",
                               "--budgets", "1e6", "--plan231", f"{t}/plan.json"])
    os.makedirs(a.out, exist_ok=True)
    class D1:
        rank, world = 0, 2
        def barrier(self): pass
    B = Q.build_data(a, D1(), print)
    sim = D.plan([(0, x[1], x[2], x[3]) for x in items], None, 8, 1024, queues=P["queues"], starts={k: v[1] for k, v in BR.items() if v[1]})
    same = [(B["C"].g[gi].name, i, n, nr) for gi, i, n, nr in B["C"].items] == [tuple(x) for x in items]
    T.check("qad220 build_data --plan231: same items and steps", same and B["steps"] == sim and B["last"] == S["last"], f"{len(B['steps'])} steps, last {B['last']}")
    # old plans unchanged when the option is off: byte-identical to plan231 on the same spec
    sp0 = json.loads(json.dumps(spec)); sp0.pop("max_deep_per_rank"); sp0["trace_hold"] = False
    json.dump(sp0, open(f"{t}/spec-off.json", "w"))
    r0 = build(P231, f"{t}/spec-off.json", f"{t}/plan-old.json")
    r1 = build(P246, f"{t}/spec-off.json", f"{t}/plan-off.json")
    old = open(f"{t}/plan-old.json", "rb").read() if r0.returncode == 0 else b""
    new = open(f"{t}/plan-off.json", "rb").read() if r1.returncode == 0 else b""
    T.check("max_deep_per_rank absent: plan246 output byte-identical to plan231 (old plans unchanged)",
            r0.returncode == r1.returncode == 0 and old == new and len(old) > 0, f"{len(old)} vs {len(new)} bytes")
    T.finish()


if __name__ == "__main__": main()
