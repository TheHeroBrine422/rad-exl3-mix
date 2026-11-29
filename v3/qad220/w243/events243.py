#!/usr/bin/env python3
"""events243.py SNAP.pickle [N] -- w243: the N last successful cap-sized growth allocations (KVView.to <- SegCacheBuf.update)
and the 14 allocator events before each, to see whether a placed bucket buffer is freed/replaced at the growth."""
import pickle
import sys

MIB = 2 ** 20
d = pickle.load(open(sys.argv[1], "rb"))
evs = (d.get("device_traces") or [[]])[0]
nwant = int(sys.argv[2]) if len(sys.argv) > 2 else 4


def site(e):
    q = [f"{f.get('line')}:{f.get('name')}" for f in (e.get("frames") or [])
         if "qad220.py" in (f.get("filename", "") or "")]
    return " <- ".join(q[:2]) if q else "-"


def fmt(e):
    return (f"{str(e.get('action')):15s} {(e.get('size') or 0)/MIB:8.1f}M "
            f"addr {str(e.get('addr'))[-9:]:>9s} {site(e)}")


grow = [i for i, e in enumerate(evs) if e.get("action") == "alloc"
        and 470 * MIB <= (e.get("size") or 0) <= 490 * MIB
        and "404:update" in site(e)]
print(f"cap-sized growth allocations: {len(grow)} (last {nwant} shown)")
for i in grow[-nwant:]:
    print(f"\n=== growth alloc at event {i}: {fmt(evs[i])} ===")
    for j in range(max(0, i - 14), i):
        print(f"  {j:7d} {fmt(evs[j])}")
