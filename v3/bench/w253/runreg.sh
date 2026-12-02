#!/bin/bash
# w253 runreg.sh -- regression probes (regress53.py) on V3 2.00 host-emb + vram, ours and oot, DFlash2 on / off; waits for the speed driver.
cd /data/w253
while pgrep -x runspeed.sh >/dev/null || pgrep -x runlist.sh >/dev/null; do sleep 20; done
for f in "v3-2.00-he rel/host-emb/qwen3.8-27b-exl3-v3-2.00bpw.rad ram" "v3-2.00-vr rel/vram/qwen3.8-27b-exl3-v3-2.00bpw.rad vram"; do
  set -- $f
  for df in on off; do for b in ours oot; do
    CLIENT=regress NSEQ=2 ./bsrv.sh $b rg-$b-$1-df$df $2 $3 $df 16448 --needle 8k --needle-tokens 14000
  done; done
done
