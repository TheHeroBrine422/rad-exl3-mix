#!/bin/bash
# w261 dl2.sh -- keptn's public dense exl3i containers for the cross-model test (one ~4 bpw file a model) -> /data/q27/models/keptn/.
# No token. Restartable (hf download resumes; a .ok marker after the size check). Keeps /data/q27 well above 100 GB free (~43 GB).
D=/data/q27/models/keptn; mkdir -p $D /data/q27/w261/logs; cd $D
get() { [ -e "$2.ok" ] && return 0; hf download "$1" "$2" --local-dir . > /data/q27/w261/logs/dl2-$2.log 2>&1; [ -s "$2" ] && touch "$2.ok" && echo "ok $2" || echo "FAIL $2"; }
get keptn/ornith-1.5-9b-exl3 ornith-1.5-9b-exl3-v3-m410.rad
get keptn/gemma4-12b-exl3 gemma4-12b-exl3-4.07bpw.rad
get keptn/nemotron-3.5-bolt-e4b-exl3 nemotron-3.5-bolt-e4b-exl3-4.07bpw.rad
get keptn/gemma4-31b-exl3 gemma4-31b-exl3-4.07bpw.rad
echo DL2_DONE
