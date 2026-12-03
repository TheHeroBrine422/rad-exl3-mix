#!/bin/bash
# w253: public HF files for the 27B V3 / V3.1 at 2.00 / 3.00 (host-emb + vram) onto dad1. Restartable (hf skips finished files).
cd /data/w253 && mkdir -p rel && export HF_HUB_DISABLE_PROGRESS_BARS=1
R=Hero422/qwen3.8-27b-exl3-v3-rad
for f in host-emb/qwen3.8-27b-exl3-v3-2.00bpw.rad vram/qwen3.8-27b-exl3-v3-2.00bpw.rad \
         v3.1-qad/host-embed/qwen3.8-27b-exl3-v3.1-2.00bpw.rad v3.1-qad/vram/qwen3.8-27b-exl3-v3.1-2.00bpw.rad \
         host-emb/qwen3.8-27b-exl3-v3-3.00bpw.rad vram/qwen3.8-27b-exl3-v3-3.00bpw.rad \
         v3.1-qad/host-embed/qwen3.8-27b-exl3-v3.1-3.00bpw.rad v3.1-qad/vram/qwen3.8-27b-exl3-v3.1-3.00bpw.rad; do
  hf download $R $f --local-dir /data/w253/rel && echo "DONE $f" || echo "FAIL $f"
done
