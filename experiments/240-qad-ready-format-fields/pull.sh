#!/bin/bash
# pull.sh PHASE [DEST] -- copy phase1 / phase2 / phase0 results (result.json, train.jsonl, score.f32; no checkpoints) from box2 to data/w250/PHASE
P=${1:-phase1}; R=/workspace/forks/rad-exl3-mix-w250/data/w250/$P; mkdir -p $R
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/card_session_ed25519 -p 2241 root@127.0.0.1 \
  "cd /data/q27/w250/$P && find . -maxdepth 2 \( -name result.json -o -name train.jsonl -o -name score.f32 \) -print0 | tar --null -T - -cf -" 2>/dev/null | tar -xf - -C $R 2>/dev/null
ls $R | wc -l
