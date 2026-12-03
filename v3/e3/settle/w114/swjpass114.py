#!/usr/bin/env python3
"""swjpass114.py CONF ROOT META LEVELDIR... -- one swj level pass outside rxrun's ladder loop (../w114.md "Common"):
rxrun.run.Run.swj (same rxq.swjfit arguments, env, locks, swj-times.jsonl) on a ROOT whose level dirs are symlinks to
LEVELDIR (an rxrun level dir: LEVELDIR/level is the assembled level), with CONF's settings / env / device and META as
swj_meta. Output ROOT/swj/<level name>/ (.done per source). Restartable (swjfit's scratch / progress)."""
import json, os, sys

from rxrun import run as R
from rxq import ladder

conf, root, meta, dirs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
c = R.load_conf(conf); c = dict(c, root=root, swj_meta=meta)
os.makedirs(root, exist_ok=True)
lvs = []
for d in dirs:
    d = os.path.abspath(d.rstrip("/")); name = os.path.basename(d)
    st = json.load(open(f"{d}/level/stamp.json"))[-1]
    if not os.path.islink(f"{root}/{name}"): os.symlink(d, f"{root}/{name}")
    lvs.append({"name": name, "K": float(st["K"]), "codebook": st["codebook"]})
r = R.Run(c)
r.status = lambda *a, **k: ""          # the ladder status line needs ladder levels (pass, jobs): not these
r.swj(lvs)
print("SWJPASS DONE " + json.dumps({"root": root, "meta": meta, "levels": [v["name"] for v in lvs],
                                    "tag": "+".join(ladder.fmt_k(v["K"]) for v in lvs)}))
