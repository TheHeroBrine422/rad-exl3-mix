#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""run252.py TAG... (box2) -- w252: record the bf16 goldens of the JN sets (TP2, bf16 KV, top-512) with w232's chain (chain232.py: chunks, merge, genmask, check), on a card pair taken
through the global card locks.
  The pair: (2,3) or (0,1), whichever has BOTH locks free first (polled every 0.2 s; the first lock is dropped again after 3 s when the partner is busy, so a queue job is never kept waiting on a half pair),
  plus the ram lock (shared), lock order card -> ram. The locks are held by THIS process for all the sets in a row; chain232 runs with a private dummy lock dir (so it never competes with itself) and
  W232_TP4=0 (a chunk that does not fit TP2 is reported, never moved to four cards behind the queue).
  Per set TAG (calib | gap | ood): docs in /data/q27/w252/<TAG>/docs (from select252.py), output QROOT/slices/golden-jn<TAG> (+ .jsonl, + corpus.meta.jsonl inside), log /data/q27/w252/<TAG>/chain.log.
Restartable (chain232 skips recorded chunks / the finished golden). Stop between sets: touch /data/q27/w252/STOP-rec."""
import fcntl, os, subprocess, sys, time

Q = "/data/q27"; W = Q + "/w252"; LOCKS = Q + "/locks"; QROOT = Q + "/queue"
CODE = Q + "/w252/code/v3/qad232"; PY = Q + "/venv/bin/python"
PAIRS = [(2, 3), (0, 1)]


def log(s):
    with open(f"{W}/run252.log", "a") as f: f.write(f"{time.strftime('%m-%d %H:%M:%S')} {s}\n")


def take_pair():
    t0 = time.time(); said = False
    while True:
        if os.path.exists(f"{W}/STOP-rec"): sys.exit(0)
        for a, b in PAIRS:
            fa = os.open(f"{LOCKS}/card{a}.lock", os.O_RDWR | os.O_CREAT)
            try: fcntl.flock(fa, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError: os.close(fa); continue
            t1 = time.time(); fb = os.open(f"{LOCKS}/card{b}.lock", os.O_RDWR | os.O_CREAT); got = False
            while time.time() - t1 < 3:
                try: fcntl.flock(fb, fcntl.LOCK_EX | fcntl.LOCK_NB); got = True; break
                except OSError: time.sleep(0.1)
            if not got: os.close(fb); os.close(fa); continue
            fr = os.open(f"{LOCKS}/ram.lock", os.O_RDWR | os.O_CREAT)
            fcntl.flock(fr, fcntl.LOCK_SH)
            return (a, b), [fa, fb, fr]
        if not said and time.time() - t0 > 120: log("waiting for a free card pair"); said = True
        time.sleep(0.2)


def main():
    tags = sys.argv[1:]
    os.makedirs(f"{W}/locks-dummy", exist_ok=True)
    pair, fds = take_pair(); log(f"holding cards {pair} for {tags}")
    try:
        for tag in tags:
            final = f"{QROOT}/slices/golden-jn{tag}"
            if os.path.exists(f"{final}/.done"): log(f"{tag}: golden exists"); continue
            if os.path.exists(f"{W}/STOP-rec"): break
            r = f"{W}/{tag}"; os.makedirs(r, exist_ok=True)
            env = dict(os.environ, W232_ROOT=r, W232_CODE=CODE, W232_FINAL=final, W232_CORPUS_OUT=f"{QROOT}/slices/golden-jn{tag}.jsonl", W232_MASK_OUT=f"{r}/xg-jn{tag}.u8", W232_POLL="1",
                       W232_LOCKS=f"{W}/locks-dummy", W232_CARDS_A=",".join(map(str, pair)), W232_TP4="0", W232_BLOCKING="0", W232_MIN_GB="120", TZ="America/Chicago")
            log(f"{tag}: chain start")
            os.makedirs(f"{r}/logs", exist_ok=True)
            with open(f"{r}/logs/chain.out", "a") as f:
                rc = subprocess.run([PY, "-I", f"{CODE}/chain232.py"], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env).returncode
            log(f"{tag}: chain rc {rc}")
            if rc: break
    finally:
        for f in fds: os.close(f)
        log("locks released")


if __name__ == "__main__": main()
