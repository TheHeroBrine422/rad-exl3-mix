#!/usr/bin/env python3
"""analyze242.py SNAP.pickle [TOP] -- w243: turn a PyTorch memory snapshot into a small text summary.

Prints allocator totals, live/free block sizes by the innermost user frame (qad220.py / triton / app code),
the last allocation/free events before the OOM, and the OOM event's full user stack. Run on box2: the
pickle is large, the summary is small.
"""
import collections
import pickle
import sys

GIB = 2**30
MIB = 2**20
SKIP = ("/torch/", "libtorch", "aten/src", "<frozen")


def frames_user(frames):
    """stack frames outside torch internals, innermost first (PyTorch snapshot frames are innermost-first)"""
    out = []
    for f in frames or []:
        fn = f.get("filename", "") or ""
        if any(s in fn for s in SKIP):
            continue
        out.append(f"{fn.rsplit('/', 1)[-1]}:{f.get('line')} {f.get('name')}")
    return out


def site(frames):
    u = frames_user(frames)
    return u[0] if u else "(torch internal)"


def mb(x):
    try:
        return int(x) / MIB
    except (TypeError, ValueError):
        return None


def main():
    path = sys.argv[1]
    topn = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    d = pickle.load(open(path, "rb"))
    segs = d.get("segments", [])
    tot = collections.Counter()
    for s in segs:
        for k in ("total_size", "allocated_size", "active_size", "requested_size"):
            tot[k] += s.get(k, 0) or 0
    print(f"SNAPSHOT {path}")
    print(f"segments {len(segs)}  total {tot['total_size']/GIB:.2f} GiB  allocated {tot['allocated_size']/GIB:.2f} GiB"
          f"  active {tot['active_size']/GIB:.2f} GiB  inactive {(tot['allocated_size']-tot['active_size'])/GIB:.2f} GiB")
    print("allocator_settings", {k: v for k, v in (d.get("allocator_settings") or {}).items()
                                 if k in ("PYTORCH_CUDA_ALLOC_CONF", "max_split_size", "garbage_collection_threshold",
                                          "expandable_segments", "roundup_power2_divisions")})

    live, dead = [], []
    for si, s in enumerate(segs):
        for b in s.get("blocks", []):
            st = b.get("state")
            rec = (b.get("size", 0), b.get("requested_size", 0), st, si, site(b.get("frames")), s.get("stream"))
            (live if st == "active_allocated" else dead).append(rec)
    print(f"\nLIVE blocks {len(live)}  sum {sum(x[0] for x in live)/GIB:.2f} GiB   "
          f"FREE/inactive blocks {len(dead)}  sum {sum(x[0] for x in dead)/GIB:.2f} GiB")
    by = collections.Counter()
    cnt = collections.Counter()
    for sz, req, st, si, sc, stream in live:
        by[sc] += sz
        cnt[sc] += 1
    print("\nLIVE bytes by innermost user frame (top 25):")
    for sc, sz in by.most_common(25):
        print(f"  {sz/GIB:7.3f} GiB  n={cnt[sc]:5d}  {sc}")

    print("\nLARGEST live blocks (top %d):" % topn)
    for sz, req, st, si, sc, stream in sorted(live, reverse=True)[:topn]:
        print(f"  {sz/MIB:9.1f} MiB  req {req/MIB:9.1f}  seg {si:3d} stream {stream}  {sc}")

    hist = collections.Counter()
    for sz, req, st, si, sc, stream in dead:
        hist[sz // MIB] += 1
    print("\nFREE/inactive block sizes (MiB, count), largest 25:")
    print("  " + "  ".join(f"{k}MiB:{v}" for k, v in sorted(hist.items(), reverse=True)[:25]))

    tr = d.get("device_traces", [])
    evs = tr[0] if tr else []
    oom = [i for i, e in enumerate(evs) if "oom" in str(e.get("action"))]
    print(f"\nDEVICE trace events {len(evs)}  OOM events {len(oom)}")
    if oom:
        e = evs[oom[0]]
        print(f"OOM event size {mb(e.get('size'))} MiB; user stack (innermost first):")
        for sc in frames_user(e.get("frames"))[:18]:
            print("   ", sc)
    start = max(0, (oom[0] if oom else len(evs)) - 30)
    print("\nLast 30 allocator events before OOM:")
    for e in evs[start:(oom[0] if oom else len(evs))]:
        sz = mb(e.get("size"))
        szs = f"{sz:9.1f} MiB" if sz is not None else "       -     "
        print(f"  {str(e.get('action')):16s} {szs} addr {e.get('addr')} {site(e.get('frames'))}")


if __name__ == "__main__":
    main()
