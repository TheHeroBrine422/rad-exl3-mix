#!/usr/bin/env python3
"""rpk.py DB [DB2 ...] -- per-kernel durations from rocprofv3 --kernel-trace databases (rocpd sqlite): kernel name (shortened), calls,
median / min us, grid. For bench_twopass runs (plain HIP; radiance itself cannot be traced, PERF.md)."""
import sqlite3, statistics as st, sys, re
for db in sys.argv[1:]:
    c = sqlite3.connect(db)
    names = dict(c.execute("select id, display_name from rocpd_info_kernel_symbol"))
    rows = {}
    for kid, s, e, gx, gy, gz in c.execute("select kernel_id, start, end, grid_size_x, grid_size_y, grid_size_z from rocpd_kernel_dispatch"):
        n = re.sub(r"\(.*", "", names.get(kid, str(kid)))[:110]
        rows.setdefault((n, gx, gy, gz), []).append((e - s) / 1e3)
    print(db)
    for (n, gx, gy, gz), v in sorted(rows.items(), key=lambda kv: -sum(kv[1])):
        print(f"  {len(v):5d} {st.median(v):9.1f} {min(v):9.1f}  grid {gx}x{gy}x{gz}  {n}")
