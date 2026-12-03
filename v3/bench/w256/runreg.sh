#!/bin/bash
# w256 runreg.sh BUILD... -- regression probes (regress53.py: greedy text + decode logprob probes, image, needle at 8k / 14k, DFlash2
# acceptance) on V3 2.00 host-emb, DFlash2 on / off, one server per (build, DF); skips rows already done.
cd /data/w256
for df in on off; do for b in "$@"; do
  CLIENT=regress NSEQ=2 ./bsrv.sh $b rg-$b-he2-df$df rel/host-emb/qwen3.8-27b-exl3-v3-2.00bpw.rad ram $df 16448 --needle 8k --needle-tokens 14000
done; done
