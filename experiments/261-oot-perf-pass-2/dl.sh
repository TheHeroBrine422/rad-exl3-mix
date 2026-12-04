#!/bin/bash
# w261 dl.sh -- public HF files this pass needs beyond box2's local 2.00..5.00 host-emb files: 27B V3 6.00 host-emb (Hero422, ours) and
# keptn's Gemma-4-26B-A4B exl3i containers (MoE e2e; m300 = experts 3.00 / trunk K5, m475 = experts 4.74 / trunk K6). No token.
# Restartable (hf download resumes; a .ok marker per file after the size check).
W=/data/q27/w261; mkdir -p $W/files; cd $W/files
get() { # repo path size
  [ -e "$2.ok" ] && return 0
  hf download "$1" "$2" --local-dir . > $W/logs/dl-$(basename $2).log 2>&1
  [ "$(stat -c %s "$2" 2>/dev/null)" = "$3" ] && touch "$2.ok" && echo "ok $2" || echo "FAIL $2"
}
get Hero422/qwen3.8-27b-exl3-v3-rad host-emb/qwen3.8-27b-exl3-v3-6.00bpw.rad 24500760576
get keptn/gemma-4-26b-a4b-exl3 gemma4-26b-a4b-exl3-v3-m300.rad 15150690304
get keptn/gemma-4-26b-a4b-exl3 gemma4-26b-a4b-exl3-v3-m475.rad 20803235840
get keptn/gemma-4-26b-a4b-exl3 SHA256SUMS.txt 392
echo DL_DONE
