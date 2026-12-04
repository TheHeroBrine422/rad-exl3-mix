#!/usr/bin/env python3
"""mkprof.py CARD TP FILES BUILDS -- w271 profile rows (PROF=1, RADIANCE_PROFILE_EVERY=8; windows by profwin.py): one server a (build, file, TP,
DFlash2): decode b1 at ctx 0, 32k (and 128k for a file with '+'), batches 4 / 8 / 16 (DFlash2 on only); the long units' prefill tables give the
prefill profile. Tags prof-BUILD-FILE-tpT-dfD."""
import sys
card, tp = int(sys.argv[1]), int(sys.argv[2]); files, builds = sys.argv[3].split(","), sys.argv[4].split(",")
E = "''"
for f0 in files:
    f, long = f0.rstrip("+"), f0.endswith("+")
    emb = "-" if f.startswith("g") else "ram"
    dec = "0:1:0,32k:1:0" + (",128k:1:0" if long else "")
    for df in ("off", "on"):
        for b in builds:
            env = f"CARD={card},NSEQ=16,TP={tp},PROF=1" + (",CARD2=2" if tp == 2 else "")
            bat = "4:1:0,8:1:0,16:1:0" if df == "on" else "8:1:0"
            print(f"{env} {b} prof-{b}-{f}-tp{tp}-df{df} rel/{f}.rad {emb} {df} 139264 --pf {E} --dec1 {dec} --batches {bat}")
