#!/bin/bash
# w271c verify2.sh -- once the first verify loop is gone (no "bash verify.sh r|k" running): verify.sh r and k again with KTQNAMES=1 (fresh tools/ copies).
W=/data/q27/w271; cd $W
while pgrep -f "^bash verify.sh [rk]$" > /dev/null; do sleep 20; done
for n in r k; do
  [ -s logs/verify-$n.sum ] && mv logs/verify-$n.sum logs/verify-$n-run1.sum
  (cd src-$n && git checkout -q tools/verify_oot.sh tools/smoke_docker_oot.sh)
  KTQNAMES=1 CARD=3 J=24 bash verify.sh $n
done
echo VERIFY2_DONE >> logs/c271b.out
