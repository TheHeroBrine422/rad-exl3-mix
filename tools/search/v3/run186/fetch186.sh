#!/bin/bash
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
# fetch186.sh [ARM...] -- copy the scored arms' rows files from ds8 (refs/w163-<arm>-diag186.json.rows) into
# data/lc186/rows/<arm>.rows and the census / radmix / score logs into data/lc186/logs/. Arms not yet scored are skipped.
# Run on the VM from anywhere; ssh helper: /workspace/rad-local/bin/ssh-ds8.sh.
REPO=/workspace/rad-exl3-mix/data/lc186; SSH=/workspace/rad-local/bin/ssh-ds8.sh
mkdir -p $REPO/rows $REPO/logs
ARMS=${*:-pick uni E-t2875 E-bf16 H-u4 A-bf16ab L0-K2.5 L8-K2.5 ATT-K2.5 GDN-K2.5 ATT-early ATTout-early ATT-L3 ATT-L7 ATTnoout-early ATT-late FFN-early SSMout-early}
for A in $ARMS; do
  if timeout 120 $SSH "test -s /data/q27/srch183/refs/w163-$A-diag186.json.rows" 2>/dev/null; then
    timeout 300 $SSH "cat /data/q27/srch183/refs/w163-$A-diag186.json.rows" > $REPO/rows/$A.rows
    timeout 60 $SSH "cat /data/q27/w163/logs/$A.census.txt" > $REPO/logs/$A.census.txt 2>/dev/null
    timeout 60 $SSH "test -s /data/q27/w163/logs/$A.census-full.txt && cat /data/q27/w163/logs/$A.census-full.txt" > $REPO/logs/$A.census-full.txt 2>/dev/null
    [ -s $REPO/logs/$A.census-full.txt ] || rm -f $REPO/logs/$A.census-full.txt
    timeout 60 $SSH "cat /data/q27/w163/logs/$A.radmix.log" > $REPO/logs/$A.radmix.log 2>/dev/null
    timeout 60 $SSH "cat /data/q27/srch183/refs/w163-$A-diag186.log" > $REPO/logs/$A.score.log 2>/dev/null
    echo "fetched $A ($(stat -c %s $REPO/rows/$A.rows) bytes)"
  else
    echo "not scored yet: $A"
  fi
done
