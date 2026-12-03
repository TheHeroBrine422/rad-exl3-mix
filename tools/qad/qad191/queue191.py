#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""queue191.py CARD PLAN.json (w170, #191, box2) -- one worker a card: works through the plan's job list in order and
runs the first job whose inputs exist and that no other worker has claimed:
  train ARM       run191.sh ARM CARD <the arm's flags>                (done: runs/ARM/ckpt-1e+06/.done)
  t ARM SET       tscore191.py judge/ARM-SET.npz on the judge set     (torch path, A8; ARM ctl = untrained)
  s ARM           eval191.py ARM served/ on both judge sets           (served path; L-off arms, ctl; asis = the gate)
Claims are directories q/claim/JOB (mkdir is atomic) holding the worker's card; a worker drops its own card's claims
at start (they are stale: one worker a card). Done markers q/done/JOB. A train job starts only with >= --min-avail GiB
of MemAvailable and, for a B arm, fewer than --max-b B arms in their block stage (host RAM: its trajectories).
A new worker first waits for its card's lock (a job of an earlier worker may still run) and adopts that job if it finished.
q/STOP: exit after the current job. A job that fails 3 times stays claimed (q/fail-JOB counts). Restartable: rerun the same line; finished jobs are skipped and runs resume."""
import argparse, json, os, shutil, subprocess, sys, time

W = "/data/q27/w170"
ap = argparse.ArgumentParser(); ap.add_argument("card", type=int); ap.add_argument("plan")
ap.add_argument("--min-avail", type=float, default=40.0); ap.add_argument("--max-b", type=int, default=4)
a = ap.parse_args()
P = json.load(open(a.plan)); C = a.card
Q = f"{W}/q"; os.makedirs(f"{Q}/claim", exist_ok=True); os.makedirs(f"{Q}/done", exist_ok=True)
logf = open(f"{Q}/card{C}.log", "a")
def log(s):
    logf.write(time.strftime("%m-%d %H:%M:%S ") + s + "\n"); logf.flush()
import fcntl
stale = [j for j in os.listdir(f"{Q}/claim") if open(f"{Q}/claim/{j}/card").read().strip() == str(C) and not os.path.exists(f"{Q}/done/{j}")]
if stale:                                                    # a job left by an earlier worker of this card may still run: wait for the card
    with open(f"/data/q27/locks/card{C}.lock", "w") as lk: fcntl.flock(lk, fcntl.LOCK_EX)
arms = {x["name"]: x for x in P["arms"]}
J = P["judge"]; sets = J["sets"]
ENV = f"cd {W} && source env.sh && "
STU = "--model $MODEL --level $VL --head $HD --head-perm $PERM --emb $EMB --ab $AB --build-lock $W/build.lock"


def ck(arm): return f"{W}/runs/{arm}/ckpt-1e+06"


def jobs():
    out = [("t", "ctl", s) for s in sets] + [("s", "ctl"), ("s", "asis")]
    for x in P["arms"]:
        out.append(("train", x["name"]))
        out += [("t", x["name"], s) for s in sets]
        if not x["L"]: out.append(("s", x["name"]))
    return out


def name(j): return "-".join(j)
def done(j): return os.path.exists(f"{Q}/done/{name(j)}")
def ready(j):
    if j[0] == "train":                                      # T arms: their data order's teacher taps must be finished
        f = arms[j[1]]["flags"].split()
        return "--taps" not in f or os.path.exists(f[f.index("--taps") + 1] + "/.done")
    return j[1] in ("ctl", "asis") or os.path.exists(f"{ck(j[1])}/.done")


def avail():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 2**20
    return 0


def b_running():
    """B arms in their block stage (claimed, no runs/ARM/block.done yet): each holds ~3 x 3 GB of trajectories in host RAM"""
    return sum(1 for d in os.listdir(f"{Q}/claim") if d.startswith("train-") and arms[d[6:]]["B"] and not os.path.exists(f"{Q}/done/{d}")
               and not os.path.exists(f"{W}/runs/{d[6:]}/block.done"))


def cmd(j):
    if j[0] == "train":
        return ENV + f"bash $CODE/tools/qad/qad191/run191.sh {j[1]} {C} {arms[j[1]]['flags']}"
    if j[0] == "t":
        c = f"--ckpt {ck(j[1])}" if j[1] != "ctl" else ""
        return ENV + (f"mkdir -p judge && exec {{f}}>/data/q27/locks/card{C}.lock && flock -n $f && ROCR_VISIBLE_DEVICES={C} nice -n 5 "
                      f"$PY $CODE/tools/qad/qad191/tscore191.py judge/{j[1]}-{j[2]}.npz --golden {sets[j[2]]} {c} {STU} --seg 2048")
    if j[0] == "s":
        c = f"--ckpt {ck(j[1])}" if j[1] not in ("ctl", "asis") else ("--as-is" if j[1] == "asis" else "")
        sl = " ".join(f"--slice {k}={g}" for k, g in sets.items() if j[1] != "asis" or k == J["gate_set"])
        return ENV + (f"nice -n 5 $PY $CODE/tools/qad/qad191/eval191.py {j[1]} served --vlevel $VL --template {J['template']} "
                      f"--host {J['host']} --pack-home /data/q27/rad10-e157b/home --card {C} {c} {sl}")


def ok(j):
    if j[0] == "train": return os.path.exists(f"{ck(j[1])}/.done")
    if j[0] == "t": return os.path.exists(f"{W}/judge/{j[1]}-{j[2]}.npz")
    return os.path.exists(f"{W}/served/{j[1]}/result.json")


for j in stale:
    jj = tuple(j.split("-", 2)) if not j.startswith("train-") else ("train", j[6:])
    if ok(jj): open(f"{Q}/done/{j}", "w").close(); log(f"adopted {j}: finished by an earlier worker")
    else: shutil.rmtree(f"{Q}/claim/{j}"); log(f"stale claim {j} dropped")
log(f"worker card {C} start, {len(jobs())} jobs")
while not os.path.exists(f"{Q}/STOP"):
    todo = [j for j in jobs() if not done(j)]
    if not todo: log("all done"); break
    ran = False
    for j in todo:
        if not ready(j): continue
        if j[0] == "train" and (avail() < a.min_avail or (arms[j[1]]["B"] and b_running() >= a.max_b)): continue
        try: os.mkdir(f"{Q}/claim/{name(j)}")
        except FileExistsError: continue
        open(f"{Q}/claim/{name(j)}/card", "w").write(str(C))
        log(f"run {name(j)}"); t0 = time.time()
        with open(f"{Q}/card{C}.out", "a") as fo:
            rc = subprocess.call(["bash", "-c", cmd(j)], stdout=fo, stderr=subprocess.STDOUT)
        if rc == 0 and ok(j): open(f"{Q}/done/{name(j)}", "w").close(); log(f"done {name(j)} in {time.time() - t0:.0f} s")
        else:
            fl = f"{Q}/fail-{name(j)}"; n = (int(open(fl).read()) if os.path.exists(fl) else 0) + 1; open(fl, "w").write(str(n))
            log(f"FAIL {name(j)} rc {rc} after {time.time() - t0:.0f} s (failure {n})")
            if n < 3: shutil.rmtree(f"{Q}/claim/{name(j)}")             # a job failing 3 times keeps its claim: left for a look
            time.sleep(120)
        ran = True; break
    if not ran: time.sleep(60)
log("worker exit")
