#!/bin/bash
# q08.sh K CODEBOOK OUT [ourq args...] -- tools/proxy2b/q2b.sh's 0.8B quant (same ourq settings: qtf2, scaled Hessian, damping
# 0.025, input groups 0.005 / 0.05 below K1, every trunk layer, --save-wq) on gpubox (ROCm venv, the patched exllamav3's
# ext sources for --frac-ext). Needs B C M H PY (env.sh); the caller holds the card lock.
K=$1 CB=$2 O=$3; shift 3
W=$B/p08; mkdir -p $W/challenge/hessians; ln -sfn $H $W/challenge/hessians/calib
$PY -c "import json; c=json.load(open('$M/config.json')); c['quantization_config']={'quant_method': 'exl3'}; json.dump(c, open('$W/template.json', 'w'))"
SIGIN=$($PY -c "print(0.05 if $K < 1 else 0.005)")
mkdir -p $B/tmp/q08-run && cd $B/tmp/q08-run   # an empty dir: nothing importable beside the scripts
RXM_WORK=$W RXM_CKPT=$M RXM_TEMPLATE=$W/template.json TORCH_EXTENSIONS_DIR=$B/torch_ext ROCM_HOME=/opt/rocm \
  PYTORCH_ROCM_ARCH=gfx1201 MAX_JOBS=4 \
  $PY $C/tools/quantize/ourq.py -K $K -o $O --device 0 --layers 0-23 --codebook $CB --qtf2 \
  --frac-ext /data/exllamav3/exllamav3/exllamav3_ext --scaled-hessian --sigma-reg 0.025 --sigma-reg-in $SIGIN --save-wq "$@"
