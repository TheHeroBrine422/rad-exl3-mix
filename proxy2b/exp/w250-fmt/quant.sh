#!/bin/bash
# quant.sh OUTTMPL KLIST [ourq args...] -- ourq.py on the 0.8B on box2 with the trunk ladder's settings (q2b.sh: qtf2, scaled
# Hessian, damping 0.025, input groups 0.005) and the V3 mad codebook, every trunk layer, dequantized weights saved
# (--save-wq). OUTTMPL contains {K}. Hessians /data/q27/w250/data/h08/calib. Run under the card's flock; CARD env = HIP index.
O=$1 KL=$2; shift 2
source /data/q27/w250/env.sh
W=${Q250_WORK:-/data/q27/w250/q08work}; mkdir -p $W/challenge/hessians; ln -sfn ${Q250_HESS:-/data/q27/w250/data/h08/calib} $W/challenge/hessians/calib
$PY -c "import json; c=json.load(open('$W06_CKPT/config.json')); c['quantization_config']={'quant_method': 'exl3'}; json.dump(c, open('$W/template.json', 'w'))"
mkdir -p /tmp/q250-run-${CARD:-0} && cd /tmp/q250-run-${CARD:-0}
export HIP_VISIBLE_DEVICES=${CARD:-0}
PYTHONPATH=/data/q27/w250/stage/exl3 RXM_WORK=$W RXM_CKPT=${Q250_CKPT:-$W06_CKPT} RXM_TEMPLATE=$W/template.json \
  $PY $P2B/../quantize/ourq.py -K $KL -o "$O" --device 0 --layers ${Q250_LAYERS:-0-23} --codebook mad --qtf2 \
  --frac-ext /data/q27/w250/stage/exl3/exllamav3/exllamav3_ext --scaled-hessian --sigma-reg 0.025 --sigma-reg-in 0.005 --save-wq "$@"
