#!/usr/bin/env python3
"""bw.py OUT.json -- #176 (w138): the card's measured memory bandwidth (torch on the one visible card; run under the
card lock with ROCR_VISIBLE_DEVICES set). Device-to-device copy (read + write), read-only reduction (sum), write-only
fill; 4 GiB buffers, best and median of 20 timed repeats after 3 warmups (hip events)."""
import json, statistics, sys
import torch

dev = torch.device("cuda:0")
n = 1 << 30  # float32 elements = 4 GiB
a = torch.empty(n, dtype=torch.float32, device=dev).uniform_()
b = torch.empty_like(a)


def timeit(fn, nbytes, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) / 1e3)
    return {"best_GBps": nbytes / min(ts) / 1e9, "median_GBps": nbytes / statistics.median(ts) / 1e9, "bytes": nbytes, "reps": reps}


r = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "hip": torch.version.hip,
     "pci_bus_id": getattr(torch.cuda.get_device_properties(0), "pci_bus_id", None),
     "copy_d2d": timeit(lambda: b.copy_(a), 2 * 4 * n),
     "read_sum": timeit(lambda: a.sum(), 4 * n),
     "write_fill": timeit(lambda: b.fill_(1.0), 4 * n)}
json.dump(r, open(sys.argv[1], "w"), indent=1)
print(json.dumps(r))
