# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""pmon.py OUT.jsonl [--secs S] [--dt DT] -- passive split of the search's eval path on a host (#185, w161).

Polls /proc (read only) for the eval unit's child processes -- radmix, census.py, radiance (--model .../mixes/<tag>.rad)
-- and writes one line per finished process: kind, tag, first / last seen (unix s), CPU s (utime + stime), the state
samples (R / S / D) and the top wchan, and /proc/PID/io (read_bytes / write_bytes = storage, rchar / wchar = all).
With the units' req.json and <tag>.mix mtimes (written before conv.lock is taken) that splits an eval into
queue -> lock wait -> radmix -> census -> card wait -> radiance. Touches nothing it watches."""
import collections, json, os, re, sys, time

KINDS = (("radmix", re.compile(r"/radmix\x00(\S+?)(?:\.part)?\x00")),
         ("census", re.compile(r"census\.py\x00(\S+?)\x00")),
         ("radiance", re.compile(r"/radiance\x00--model\x00(\S+?)\x00")))
TCK = os.sysconf("SC_CLK_TCK")


def tag_of(p):
    return os.path.basename(p).removesuffix(".part").removesuffix(".rad")


def scan():
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit(): continue
        try: cl = open(f"/proc/{d}/cmdline", "rb").read().decode(errors="replace")
        except OSError: continue
        for k, rx in KINDS:
            m = rx.search(cl + "\x00")
            if m: out[int(d)] = (k, tag_of(m.group(1))); break
    return out


def sample(pid):
    try:
        st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        io = dict(l.split(": ") for l in open(f"/proc/{pid}/io").read().splitlines())
        wc = open(f"/proc/{pid}/wchan").read().strip()
    except (OSError, ValueError): return None
    return st[0], (int(st[11]) + int(st[12])) / TCK, {k: int(v) for k, v in io.items()}, wc


def main():
    a = sys.argv[1:]; out = a[0]
    secs = float(a[a.index("--secs") + 1]) if "--secs" in a else 1800.0
    dt = float(a[a.index("--dt") + 1]) if "--dt" in a else 0.25
    live = {}; t_end = time.time() + secs; f = open(out, "a", buffering=1)
    while time.time() < t_end:
        now = time.time(); seen = scan()
        for pid, (k, tag) in seen.items():
            s = sample(pid)
            if s is None: continue
            r = live.setdefault(pid, dict(pid=pid, kind=k, tag=tag, t0=now, states=collections.Counter(), wchan=collections.Counter()))
            r["t1"] = now; r["cpu"] = s[1]; r["io"] = s[2]; r["states"][s[0]] += 1
            if s[0] != "R": r["wchan"][s[3]] += 1
        for pid in [p for p in live if p not in seen]:
            r = live.pop(pid); r["wchan"] = dict(r["wchan"].most_common(4)); r["states"] = dict(r["states"])
            f.write(json.dumps(r) + "\n")
        time.sleep(max(0.0, dt - (time.time() - now)))
    for r in live.values():
        r["wchan"] = dict(r["wchan"].most_common(4)); r["states"] = dict(r["states"]); r["open"] = True
        f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
