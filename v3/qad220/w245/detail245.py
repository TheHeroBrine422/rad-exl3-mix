#!/usr/bin/env python3
"""detail245.py SNAP.pickle [MIB] -- w245: attribute large live blocks to qad220.py allocation sites by walking
the *whole* stack (the innermost frames are C allocators named python3.14:NNNN and hide the Python caller),
and print the full OOM event frames. Also shows the largest successful KV-sized allocations with their stacks."""
import collections
import pickle
import sys

path = sys.argv[1]
minmib = int(sys.argv[2]) if len(sys.argv) > 2 else 64
d = pickle.load(open(path, "rb"))
MIB = 2 ** 20


def qads(frames):
    """all qad220.py frames in a snapshot stack (innermost first)"""
    return [f"{f.get('line')}:{f.get('name')}" for f in (frames or [])
            if "qad220.py" in (f.get("filename", "") or "")]


def chain(frames, n=6):
    out = []
    for f in (frames or []):
        fn = (f.get("filename", "") or "").rsplit("/", 1)[-1]
        if fn.startswith("python3.") and not f.get("name"):
            continue
        out.append(f"{fn}:{f.get('line')} {f.get('name')}")
        if len(out) >= n:
            break
    return " <- ".join(out)


live = []
for si, s in enumerate(d.get("segments", [])):
    for b in s.get("blocks", []):
        if b.get("state") == "active_allocated" and b.get("size", 0) >= minmib * MIB:
            live.append((b["size"], si, qads(b.get("frames")), b.get("frames")))

g = collections.Counter()
for sz, si, q, _ in live:
    g[(sz // MIB, tuple(q))] += 1
print(f"LIVE blocks >= {minmib} MiB: {len(live)}, grouped by (MiB, qad220.py stack):")
for (mb, q), n in sorted(g.items(), reverse=True):
    print(f"  {n:3d} x {mb:5d} MiB   qad220 stack: {' <- '.join(q) if q else '(none)'}")

tr = d.get("device_traces", [])
evs = tr[0] if tr else []
oom = [i for i, e in enumerate(evs) if "oom" in str(e.get("action"))]
if oom:
    e = evs[oom[0]]
    print(f"\nOOM event full frames ({len(e.get('frames') or [])}):")
    for f in (e.get("frames") or []):
        fn = (f.get("filename", "") or "").rsplit("/", 1)[-1]
        print(f"   {fn}:{f.get('line')} {f.get('name')}")

print("\nLargest successful allocation events >= 300 MiB (last 40) with qad220 stack:")
big = [(i, e) for i, e in enumerate(evs)
       if e.get("action") == "alloc" and (e.get("size") or 0) >= 300 * MIB]
for i, e in big[-40:]:
    q = qads(e.get("frames"))
    print(f"  ev {i:7d} {e['size']/MIB:8.1f} MiB addr {e.get('addr')} qad220: {' <- '.join(q) if q else '(none)'}")
