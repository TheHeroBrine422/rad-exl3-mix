"""w247 launcher (trainer source untouched): runs qad220.py via runpy and, at exit, prints this rank's allocator totals (one line
'[w247] RANK=r MEMSTATS {...}': reserved / allocated peaks, alloc retries, OOMs) so that dp rank 1's cards (not in run.log's telemetry)
are checked too. W247_SNAP=DIR with W247_SNAPRANK=r records the CUDA allocator history on rank r and dumps a snapshot on any exception
(the w243 / w245 OOM snapshot)."""
import json, os, runpy, sys
import torch

RANK = os.environ.get("RANK", "?")
SNAPDIR = os.environ.get("W247_SNAP", "")
SNAPRANK = os.environ.get("W247_SNAPRANK", "3")
SNAP = bool(SNAPDIR) and RANK == SNAPRANK

if SNAP:
    torch.cuda.memory._record_memory_history(enabled="all", context="all", stacks="all", max_entries=int(os.environ.get("W247_MAXENT", "1000000")))
    print(f"[w247] RANK={RANK} memory history enabled", flush=True)


def memstats(tag):
    try:
        if not torch.cuda.is_initialized(): return
        ms = torch.cuda.memory_stats(0)
        z = {"tag": tag, "res_peak_gib": round(ms.get("reserved_bytes.all.peak", 0) / 2**30, 2), "alloc_peak_gib": round(ms.get("allocated_bytes.all.peak", 0) / 2**30, 2),
             "retries": ms.get("num_alloc_retries", 0), "ooms": ms.get("num_ooms", 0)}
        print(f"[w247] RANK={RANK} MEMSTATS {json.dumps(z)}", flush=True)
    except Exception as e:                                   # telemetry only
        print(f"[w247] RANK={RANK} MEMSTATS failed {type(e).__name__}: {e}", flush=True)


trainer = sys.argv[1]
sys.argv = [trainer] + sys.argv[2:]
try:
    runpy.run_path(trainer, run_name="__main__")
except SystemExit as e:
    memstats("exit"); raise
except BaseException as e:
    memstats("exception")
    if SNAP:
        os.makedirs(SNAPDIR, exist_ok=True); fn = os.path.join(SNAPDIR, f"rank{RANK}-oom.pickle")
        try:
            torch.cuda.memory._dump_snapshot(fn)
            print(f"[w247] RANK={RANK} SNAPSHOT {fn} {os.path.getsize(fn)} bytes for {type(e).__name__}: {e}", flush=True)
        except BaseException as ee:
            print(f"[w247] RANK={RANK} SNAPSHOT DUMP FAILED {type(ee).__name__}: {ee}", flush=True)
    raise
memstats("end")
