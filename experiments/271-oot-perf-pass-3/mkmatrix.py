#!/usr/bin/env python3
"""mkmatrix.py PASS CARD TP FILES BUILDS [TYPES] -- w271 speed list for runspeed.sh, printed. FILES / BUILDS comma-separated; a file with a
trailing '+' also gets the 128k units; TYPES a subset of "AaBbC" (default "AaB": A = DFlash2 off, a = on; B = batches DFlash2 on, b = off).
Rows (tag sp-BUILD-FILE-tpT-dfD-TYPE[-rPASS]; an even PASS reverses the row and build order):
  A  2 slots: TTFT of ~180 / ~320-token prompts and prefill 2k (DFlash2 off only), decode b1 at ctx 0 / 8k / 32k (/ 128k); each decode unit
     also gives its prompt's prefill tok/s (one request measures both)
  B  16 slots, ctx 0, batches 4 / 8 / 16
Files: q2..q6 = Qwen3.8-27B V3 host-emb 2.00..6.00 (dense exl3i), g300 / g475 = keptn's Gemma-4-26B-A4B m300 / m475 (MoE exl3i);
the cross-model set (keptn's public dense quants, ~4 bpw): q9 = ornith-1.5-9b m410 (qwen35), g12 / g31 = gemma4-12b / 31b 4.07, g4 = nemotron-3.5-bolt-e4b 4.07.
TP 2 runs on CARD and card 2. A build named i8on* runs with EXL3I_INT8_VERIFY=1 (home-i8on = a link to the build it switches)."""
import sys
p, card, tp = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
files, builds = sys.argv[4].split(","), sys.argv[5].split(",")
types = sys.argv[6] if len(sys.argv) > 6 else "AaB"
E = "''"
rr = []
for f0 in files:
    f, long = f0.rstrip("+"), f0.endswith("+")
    emb = "ram" if f in ("q2", "q3", "q4", "q5", "q6") else "-"   # our host-emb 27B files; keptn's containers: the default placement
    ml = 139264 if long else 40960
    dec = "0,8k,32k:2,128k:2:0" if long else "0,8k,32k:2"
    if "A" in types: rr.append((2, f, emb, "off", ml, f"--pf 200:5,400:5,2k --dec1 {dec} --batches {E}", "A"))
    if "a" in types: rr.append((2, f, emb, "on", ml, f"--pf 2k --dec1 {dec} --batches {E}", "A"))
    if "B" in types: rr.append((16, f, emb, "on", 4096, f"--pf {E} --dec1 {E} --batches 4,8,16", "B"))
    if "b" in types: rr.append((16, f, emb, "off", 4096, f"--pf {E} --dec1 {E} --batches 4,8,16", "B"))
    if "C" in types: rr.append((2, f, emb, "off", 40960, f"--pf 200:5,400:5 --dec1 {E} --batches {E}", "C"))
for n, f, emb, df, ml, args, typ in (rr if p % 2 else rr[::-1]):
    for b in (builds if p % 2 else builds[::-1]):
        env = f"CARD={card},NSEQ={n},TP={tp}" + (",CARD2=2" if tp == 2 else "") + (",EXL3I_INT8_VERIFY=1" if b.startswith("i8on") else "")
        tag = f"sp-{b}-{f}-tp{tp}-df{df}-{typ}" + ("" if p == 1 else f"-r{p}")
        print(f"{env} {b} {tag} rel/{f}.rad {emb} {df} {ml} {args}")
