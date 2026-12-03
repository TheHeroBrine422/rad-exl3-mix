#!/bin/bash
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
# ref-b2.sh NAME MODEL GOLDEN -- box2 copy of /data/q27/srch183/refs/ref.sh (the lead's scorer, md5 ab f1d5...): the only
# changes are the output directory (/data/q27/w163/refs instead of the search's refs dir) and the default CARDS (2 3;
# the script's own default is 7 on ds8 and 2 3 on box2). Same radiance binary, same flags, same card / ram locks.
cd /data/q27/w163/refs; N=$1; M=$2; G=${3:-/data/q27/w131/slices/golden-s173a}
[ -s $N.json.rows ] && exit 0
while :; do for c in ${CARDS:-2 3}; do
  exec 9>/data/q27/locks/card$c.lock; if flock -n 9; then
    flock -s /data/q27/locks/ram.lock env ROCR_VISIBLE_DEVICES=$c RADIANCE_HOME=/data/q27/rad10-e157b/home /data/q27/rad10-e157b/install/bin/radiance --model $M --tp 1 --kv-cache-dtype bf16 --max-model-len 16384 --max-num-seqs 1 --host-headroom-mib 8192 --kld-ref $G --kld-out $N.json.part > $N.log 2>&1
    rc=$?; [ -f $N.json.part.rows ] && mv $N.json.part.rows $N.json.rows; echo "$N rc $rc card $c"; exit $rc; fi; exec 9>&-; done; sleep 20; done
