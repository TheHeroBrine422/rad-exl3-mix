#!/usr/bin/env python3
"""g0114.py OLDCFG NEWCFG LEVELDIR... -- #149 gate G0 (../w114.md), parts (a) and (b):
(a) every job spec of each reused rxrun level (LEVELDIR/specs/L*-g*.json) equals the spec today's rxrun would write
    for that job (rxq.ladder.level_jobs with NEWCFG; rxrun.run.Run.specs' form) except level, settings_stamp, config;
    the job set is the same;
(b) OLDCFG and NEWCFG: every stamped section except post equal; post differs only in post.swj.numerics.
Part (c) (the quant code) is checked on the VM by git (d114.sh logs it). Last line "G0 PASS {json}" / "G0 FAIL {json}"."""
import json, os, sys, tomllib

from rxq import config as C, ladder

old, new, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
co, cn = C.load(old), C.load(new)
st = {"levels": {}, "cfg": {}}
ok = True
# (b)
for k in C.STAMPED:
    if k == "post": continue
    eq = co[k] == cn[k]; st["cfg"][k] = eq; ok &= eq
po, pn = json.loads(json.dumps(co["post"])), json.loads(json.dumps(cn["post"]))
po["swj"].pop("numerics", None); pn["swj"].pop("numerics", None)
st["cfg"]["post_except_swj_numerics"] = po == pn; ok &= po == pn
st["cfg"]["numerics"] = [co["post"]["swj"].get("numerics", "f32"), cn["post"]["swj"].get("numerics", "f32")]
st["stamps"] = [C.settings_stamp(co), C.settings_stamp(cn)]
# (a)
IGN = {"level", "settings_stamp", "config"}
for d in dirs:
    d = d.rstrip("/"); name = os.path.basename(d)
    K = float(json.load(open(f"{d}/level/stamp.json"))[-1]["K"])
    lv = next(v for v in ladder.levels(cn) if float(v["K"]) == K and v["codebook"] == "i8")
    have = {f[:-5]: json.load(open(f"{d}/specs/{f}")) for f in os.listdir(f"{d}/specs") if f.startswith("L") and f.endswith(".json")}
    want = {}
    for jb in ladder.level_jobs(cn, lv, "local", "w105", None):
        p = jb["params"]
        want[f"L{p['layer']:02d}-g{p['group']}"] = {"type": "rxq.quant", "version": 1, "K": ladder._kn(p["K"]), "codebook": p["codebook"],
                                                   "seed_offset": p["settings"]["seed_offset"], "keys": list(p["keys"]),
                                                   "hout_applies": bool(p["hout"])}
    bad = []
    if set(have) != set(want): bad.append(f"job sets differ: {len(set(have) ^ set(want))}")
    for n in sorted(set(have) & set(want)):
        h = {k: v for k, v in have[n].items() if k not in IGN and k != "inputs"}
        w = {k: v for k, v in want[n].items() if k != "hout_applies"}
        if h != w: bad.append(f"{n}: {h} != {w}")
        if bool(have[n]["inputs"].get("hout")) != want[n]["hout_applies"]: bad.append(f"{n}: hout")
    st["levels"][name] = {"jobs": len(have), "new_name": lv["name"], "problems": bad[:5], "n_problems": len(bad)}
    ok &= not bad
print(f"G0 {'PASS' if ok else 'FAIL'} {json.dumps(st)}")
sys.exit(0 if ok else 1)
