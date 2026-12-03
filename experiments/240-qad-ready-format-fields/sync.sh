#!/bin/bash
# sync.sh -- push this experiment's code (and w06-heal, proxy2b, quantize, tools/e3 code dirs) to box2 /data/q27/w250/stage/code
R=/workspace/forks/rad-exl3-mix-w250; T=$(mktemp -d)
tar -C $R --exclude=__pycache__ -czf $T/code.tgz quantize tools/e3/exl3cb tools/e3/exl3frac tools/e3/exl3frac2 tools/e3/exl3hash experiments/226-heph-vs-mad proxy2b mix
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/card_session_ed25519 -p 2241 root@127.0.0.1 \
  'cat > /data/q27/w250/stage/code.tgz && tar -xzf /data/q27/w250/stage/code.tgz -C /data/q27/w250/stage/code' < $T/code.tgz
rm -rf $T
