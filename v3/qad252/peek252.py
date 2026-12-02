#!/usr/bin/env python3
"""peek252.py REPO FILE [N] -- download one file of a HF dataset repo (to /data/xgap/w252/peek) and print the first N records' keys + heads (w252 scouting)."""
import gzip, json, sys, os
from huggingface_hub import hf_hub_download
repo, fn = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 2
p = hf_hub_download(repo, fn, repo_type="dataset", local_dir="/data/xgap/w252/peek")
print(repo, fn, os.path.getsize(p) // 1024, "KB")
def show(r):
    print({k: (v[:120] + f"...[{len(v)}]" if isinstance(v, str) and len(v) > 120 else v if not isinstance(v, (list, dict)) else (str(v)[:160] + f"...[{len(str(v))}]")) for k, v in r.items()})
if fn.endswith(".parquet"):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(p); print("rows", pf.metadata.num_rows, "rowgroups", pf.num_row_groups)
    t = pf.read_row_group(0).slice(0, n).to_pylist()
    for r in t: show(r)
else:
    op = gzip.open if fn.endswith(".gz") else open
    if fn.endswith(".zst"):
        import zstandard; op = lambda f, m: zstandard.open(f, m)
    with op(p, "rt") as f:
        for i, l in zip(range(n), f): 
            try: show(json.loads(l))
            except Exception as e: print("ERR", l[:120])
