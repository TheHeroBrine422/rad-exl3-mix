"""w245 diagnostic launcher: record CUDA allocator history (chosen rank) and dump a full snapshot on any
exception (the step-483 growth OOM in SegCacheBuf.update -> KVView.to). Trainer source untouched."""
import os, sys, runpy, torch

RANK = os.environ.get("RANK", "?")
SNAPDIR = os.environ.get("W245_SNAP", "")
SNAPRANK = os.environ.get("W245_SNAPRANK", "3")

if SNAPDIR and RANK == SNAPRANK:
    mx = os.environ.get("W245_MAXENT", "1000000")
    torch.cuda.memory._record_memory_history(enabled="all", context="all", stacks="all", max_entries=int(mx))
    print("[w245] RANK=" + RANK + " memory history enabled max_entries=" + mx, flush=True)

trainer = sys.argv[1]
sys.argv = [trainer] + sys.argv[2:]
try:
    runpy.run_path(trainer, run_name="__main__")
except BaseException as e:
    if SNAPDIR and RANK == SNAPRANK:
        os.makedirs(SNAPDIR, exist_ok=True)
        fn = os.path.join(SNAPDIR, "rank" + RANK + "-oom.pickle")
        try:
            torch.cuda.memory._dump_snapshot(fn)
            with open("/data/q27/w245/report-progress.log", "a") as _p:
                _p.write("SNAPSHOT3 READY " + fn + " " + str(os.path.getsize(fn)) + " bytes " + type(e).__name__ + ": " + str(e).replace("\n", " ") + "\n")
            print("[w245] RANK=" + RANK + " SNAPSHOT " + fn + " " + str(os.path.getsize(fn)) + " bytes for " + type(e).__name__ + ": " + str(e), flush=True)
        except BaseException as ee:
            print("[w245] RANK=" + RANK + " SNAPSHOT DUMP FAILED " + type(ee).__name__ + ": " + str(ee), flush=True)
    raise
