#!/usr/bin/env python3
"""sched.py JOBS.txt [--cards 0,1,2,3] -- run the jobs of a text file, one GPU job per card at a time.

JOBS.txt: one job a line, `TAG<TAB>shell command` (blank / # lines skipped; the file is re-read every time a card frees up,
so appending jobs to a running queue works). A job runs as `flock card<N>.lock bash -c CMD` with HIP_VISIBLE_DEVICES=N and
CARD=N (cards are shared by lock with every other job on the box; wait, never kill another's job), in env.sh's environment.
Done = $DONE/TAG.done exists (written by the scheduler when the command exits 0); a job another scheduler instance runs is
skipped through $DONE/TAG.lock (flock). A failed job is retried twice (resumes from its own state files), then writes TAG.fail and is not retried until it is removed. Restartable:
kill and rerun freely (the job commands themselves resume from their own state files)."""
import argparse, fcntl, os, subprocess, sys, time

ap = argparse.ArgumentParser(); ap.add_argument("jobs"); ap.add_argument("--cards", default="0,1,2,3")
ap.add_argument("--done", default="/data/q27/w250/queue"); ap.add_argument("--locks", default="/data/q27/locks")
a = ap.parse_args(); os.makedirs(a.done, exist_ok=True)

def pending():
    out = []
    for l in open(a.jobs):
        l = l.rstrip("\n")
        if not l.strip() or l.startswith("#") or "\t" not in l: continue
        tag, cmd = l.split("\t", 1)
        if os.path.exists(f"{a.done}/{tag}.done") or os.path.exists(f"{a.done}/{tag}.fail"): continue
        out.append((tag, cmd))
    return out

def worker(card):
    for tag, cmd in pending():
        lk = open(f"{a.done}/{tag}.lock", "w")
        try: fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: continue
        if os.path.exists(f"{a.done}/{tag}.done"): continue
        env = dict(os.environ, CARD=str(card), HIP_VISIBLE_DEVICES=str(card))
        log = f"/data/q27/w250/logs/{tag}.log"; t0 = time.time()
        print(time.strftime("%T"), f"card{card} start {tag}", flush=True)
        for attempt in range(3):          # GPU faults happen on this box ("illegal memory access"): retry, jobs resume from their state files
            r = subprocess.run(["flock", f"{a.locks}/card{card}.lock", "bash", "-c", f"source /data/q27/w250/env.sh; export HIP_VISIBLE_DEVICES={card}; {cmd}"],
                               stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env)
            if r.returncode == 0: break
            print(time.strftime("%T"), f"card{card} {tag} attempt {attempt + 1} rc={r.returncode}", flush=True); time.sleep(20)
        open(f"{a.done}/{tag}.{'done' if r.returncode == 0 else 'fail'}", "w").write(f"{time.time() - t0:.0f}s rc={r.returncode}\n")
        print(time.strftime("%T"), f"card{card} {'done' if r.returncode == 0 else 'FAILED'} {tag} {time.time() - t0:.0f}s", flush=True)
        return True
    return False

cards = [int(c) for c in a.cards.split(",")]
procs = {}
import multiprocessing as mp
def loop(card):
    while True:
        if not worker(card):
            if not pending(): break
            time.sleep(20)          # everything pending is running elsewhere
if __name__ == "__main__":
    ps = [mp.Process(target=loop, args=(c,)) for c in cards]
    for p in ps: p.start()
    for p in ps: p.join()
    print("SCHED DONE", flush=True)
