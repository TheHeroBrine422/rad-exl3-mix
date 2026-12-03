# env.sh -- W103_ENV for run.sh on gpubox card 0 (lead 11-11: the 4070 is out). Inputs rebuilt by setup.sh under /data/w103
# (the 4070's /data/yb copies are not reachable); code = /data/w103/code (git archive of rad-exl3-mix, REV) + this snapshot.
B=/data/w103 C=/data/w103/code; P=$C/proxy2b
M=$B/model F=$B/g08-fit1 H=$B/h08/calib META=/data/challenge/golden/calib
O=$B/run C18=$B/c18/hdiag-snap1024-dy
GS2=$B/g08-search2 GS3=$B/g08-search3 GS1= D12=
PY=/data/venv-exl3/bin/python Q2B="bash $SNAP/gpubox/q08.sh"
CARD_LOCK=/root/card0.lock RAM_LOCK=/root/ram.lock ALLOC_CONF= VRAM_CAP_GB=24
export ROCR_VISIBLE_DEVICES=0 POOLS=$C/corpora/pools/pools-v3.json B C M H PY
