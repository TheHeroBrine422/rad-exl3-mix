#!/bin/bash
# push tools/qad/qad + tools/pipeline/rxq/{__init__,deq}.py to a host dir: push.sh SSH DEST
S=$1; DEST=$2
cd /workspace/rad-exl3-mix
tar czf - --exclude=__pycache__ --exclude=tools/qad/qad/tests/push.sh tools/qad/qad tools/pipeline/rxq/deq.py tools/pipeline/rxq/swj.py tools/pipeline/rxq/mix.py tools/pipeline/rxq/qwen35.py corpora/pools/pools-v3.json corpora/pickers/golden_pick.py tools/mix/paired.py | $S "mkdir -p $DEST && tar xzf - -C $DEST"
