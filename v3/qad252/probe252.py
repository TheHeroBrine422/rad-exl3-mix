#!/usr/bin/env python3
"""probe252.py REPO... -- print licence / gated / size / file list head of HF datasets (w252 source scouting)."""
import sys
from huggingface_hub import HfApi
api = HfApi()
for r in sys.argv[1:]:
    try:
        i = api.dataset_info(r, files_metadata=False)
        lic = [t for t in (i.tags or []) if t.startswith("license")]
        fs = [s.rfilename for s in (i.siblings or [])]
        print(f"{r}: gated={i.gated} lic={lic} sha={i.sha[:10]} files={len(fs)} e.g. {fs[:6]}")
    except Exception as e:
        print(f"{r}: ERR {type(e).__name__} {str(e)[:100]}")
