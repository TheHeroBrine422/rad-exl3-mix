#!/usr/bin/env python3
"""trace245.py SNAP.pickle -- w245: summarise allocator events by qad220.py call site and size, to see the
growth-copy pattern (which sites allocate/frees which rungs) without the 1e6 raw events."""
import collections
import pickle
import sys

MIB = 2 ** 20
d = pickle.load(open(sys.argv[1], "rb"))
evs = (d.get("device_traces") or [[]])[0]


def site(e):
    q = [f"{f.get('line')}:{f.get('name')}" for f in (e.get("frames") or [])
         if "qad220.py" in (f.get("filename", "") or "")]
    return " <- ".join(q[:3]) if q else "(torch/interp)"


def bucket(mib):
    for lim, name in ((1, "<1M"), (4, "1-4M"), (16, "4-16M"), (64, "16-64M"),
                      (128, "64-128M"), (200, "128-200M"), (256, "200-256M"),
                      (400, "256-400M"), (450, "400-450M"), (500, "450-500M"),
                      (1000, "500M-1G")):
        if mib <= lim: return name
    return ">1G"


agg = collections.Counter()
for e in evs:
    act = str(e.get("action"))
    if act not in ("alloc", "free_requested", "free_completed", "segment_alloc", "segment_free", "oom"):
        continue
    sz = (e.get("size") or 0) / MIB
    agg[(act, site(e), bucket(sz))] += 1
print(f"events {len(evs)}")
for (act, sc, b), n in sorted(agg.items(), key=lambda x: (-x[1], x[0])):
    if n >= 3:
        print(f"  {n:7d}  {act:16s} {b:9s}  {sc}")

# chronological large KV allocations (>=300 MiB) from update/place sites
print("\nChronology of >=300MiB allocations at update/place sites (last 60):")
n = 0
for i, e in enumerate(evs):
    if e.get("action") == "alloc" and (e.get("size") or 0) >= 300 * MIB:
        sc = site(e)
        if ":329:to" in sc:
            print(f"  ev {i:7d} {e['size']/MIB:7.2f} MiB addr {e.get('addr')} {sc}")
            n += 1
print(f"  total {n}")
