#!/bin/bash
# wm9.sh -- w124 #164 scope 3 on box2: vision + DFlash2 in qwen35_exl3 (the tower first through its own gate, home-dev7), end to end, on the radiance
# built with a media decoder (ffbuild.sh: the frozen source, RAD_WITH_FFMPEG=ON; box2's install has none, so every
# image part was refused in wm7 / wm8). One card, after wm8's ALL DONE. Restartable. Log /data/q27/w124/logs/wm9.log.
#   pack K4AV (conv.lock + ram.lock exclusive, --no-error, home-dev6): K4A's trunk (levels/ k4.125, act a8g128) + the vision
#     tower (bf16) + incoai/Qwen3.8-27B-DFlash2 (rev 015e795; MXFP4 linears, u2 head: IQR-V4 S's recipe lines); rad-info
#   KLD K4AV dev6 AQ on (text: = K4A's 0.0798193 if the tower and the drafter change nothing in the trunk)
#   servers (the media binary, --mm-max-patches 4096), every request greedy, 64 tokens, top-20 logprobs:
#     REF    stock bf16 checkpoint, layer_offload, 30 GB pinned host pool (ram.lock exclusive): 9 image + 8 text prompts
#     OFF    K4AV dev6, spec off: the same + ask.sh (text sanity) + dstep (C 1 / 4 short, C 1 8k) + /metrics
#     ON     K4AV dev6, spec on (DFlash2, depth 7): the same prompts + dstep + /metrics (tokens a step = acceptance)
#     IQRoff / IQRon  IQR-V4 S (stock, its own DFlash2): the same prompts (off) + dstep + /metrics
#   dcmp: REF vs OFF and REF vs IQRoff (images, text), OFF vs ON and IQRoff vs IQRon (temp-0 identity of speculation)
W=/data/q27/w124; Q=/data/q27; RAD=$Q/rad/install/bin/radiance; RFF=$W/rad-ff/build/bin/radiance; CONV=$Q/rad/install/bin/rad-convert
INFO=$Q/rad/install/bin/rad-info; HF=$Q/rad/home; HD=$W/home-dev7; P=$W/packs5; R=$W/res9; L=$Q/locks
G=$W/gold/golden-search27c-c-cut13; BF=$Q/models/qwen38-27b-bf16; DF=$W/models/Qwen3.8-27B-DFlash2; IQR=$W/ref/qwen3.8-27b-iq4r-s-v4.rad
export LD_LIBRARY_PATH=$W/ff/inst/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
mkdir -p $R
ulimit -n 65536
exec >> $W/logs/wm9.log 2>&1
say() { echo "$(date -u +%T) $*"; }
say "start (pid $$)"
while [ ! -d $HD ]; do sleep 30; done
[ -x $RFF ] || { say "no $RFF"; exit 1; }
ACTSET=()
for l in $(seq 0 63); do
  if [ $((l % 4)) = 3 ]; then ws="attn_qg attn_k attn_v attn_output"; else ws="ssm_qkv ssm_z ssm_out"; fi
  for w in $ws ffn_gate_up ffn_down; do ACTSET+=(--set "exl3.act.blk.$l.$w.weight=a8g128"); done
done
if [ ! -f $P/K4AV.rad ]; then
  [ "$(df --output=avail -BG /data | tail -1 | tr -dc 0-9)" -gt 130 ] || { say "pack K4AV: under 130 GB free"; exit 1; }
  rm -f $P/K4AV.rad.part
  say "pack K4AV: waiting for conv.lock + ram.lock (exclusive)"
  ( flock -x 7; flock -x 6; say "pack K4AV: start"
    cd $Q && RADIANCE_HOME=$HD RADIANCE_HOST_DEVICES=1 nice -n 10 $CONV models/qwen38-27b-bf16 --draft-model $DF \
      --recipe $W/recipes/K4AV.recipe --set quantization_config.quant_method=exl3 "${ACTSET[@]}" --no-error \
      -o $P/K4AV.rad.part > $W/logs/pack9-K4AV.log 2>&1 && mv $P/K4AV.rad.part $P/K4AV.rad
    say "pack K4AV: rc $? $(ls -la $P/K4AV.rad 2>/dev/null | awk '{print $5}')"
  ) 7>$L/conv.lock 6>$L/ram.lock
fi
[ -f $P/K4AV.rad ] || { say "no K4AV ($W/logs/pack9-K4AV.log)"; exit 1; }
[ -f $R/info-K4AV.txt ] || $INFO $P/K4AV.rad > $R/info-K4AV.txt 2>&1

up() {   # up BIN TAG HOME MODEL MAXLEN SEQS [radiance args]
  local bin=$1 t=$2 h=$3 m=$4 ml=$5 ns=$6 i=0; shift 6
  PORT=$((8124 + CARD))
  QWEN35_EXL3_AQ=1 ROCR_VISIBLE_DEVICES=$CARD RADIANCE_HOME=$h $bin --model $m --tp 1 --kv-cache-dtype bf16 --max-model-len $ml \
    --max-num-seqs $ns --mm-max-patches 4096 --host 127.0.0.1 --port $PORT "$@" > $R/serve-$t.log 2>&1 &
  SP=$!
  while [ $i -lt 2400 ] && ! curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null; do sleep 3; i=$((i + 3)); kill -0 $SP 2>/dev/null || break; done
  curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null
}
down() { kill $SP 2>/dev/null; wait $SP 2>/dev/null; }
run() {   # run TAG HOME MODEL WHAT [radiance args]; WHAT: g (images + text) / s (dstep + metrics) / a (ask)
  local t=$1 h=$2 m=$3 wh=$4; shift 4
  [ -f $R/$t.done ] && return 0
  say "serve $t"
  if up $RFF $t $h $m 12288 4 "$@"; then
    case $wh in *g*)
      python3 $W/tools/genimg.py $PORT $W/prompts/img-prompts.jsonl $W/img $R/img-$t.jsonl 64 > $R/genimg-$t.txt 2>&1
      python3 $W/tools/gen.py $PORT $W/prompts/gen8.jsonl $R/txt-$t.jsonl 1 64 > /dev/null 2>&1 ;; esac
    case $wh in *a*) bash $W/tools/ask.sh $PORT ctx8k > $R/ask-$t.txt 2>&1 ;; esac
    case $wh in *s*)
      P=$PORT PROMPT=$W/prompts/short.txt LEVELS="1 4" bash $W/tools/dstep.sh > $R/dstep-$t-short.txt 2>&1
      P=$PORT PROMPT=$W/prompts/ctx8k.txt LEVELS="1" bash $W/tools/dstep.sh > $R/dstep-$t-8k.txt 2>&1 ;; esac
    curl -s -m 10 http://127.0.0.1:$PORT/metrics > $R/metrics-$t.txt
    touch $R/$t.done
    say "serve $t: $(grep -c '"error"' $R/img-$t.jsonl 2>/dev/null) image errors, $(grep -c '"error"' $R/txt-$t.jsonl 2>/dev/null) text errors"
  else say "serve $t: no health ($(grep -m1 '^E ' $R/serve-$t.log | cut -c1-200))"; fi
  down
}

grep -q "ALL DONE" $W/logs/wm8.log || exit 1   # one card for w124
while :; do
  for c in 3 0 1 2; do
    exec 5>$L/card$c.lock
    if flock -n 5; then CARD=$c; break 2; fi
    exec 5>&-
  done
  sleep 30
done
say "card $CARD"
exec 4>$L/ram.lock; flock -s 4
# smoke: one image on our container before the long reference run
if [ ! -f $R/smoke.done ]; then
  if up $RFF smoke $HD $P/K4AV.rad 8192 1 --num-speculative-tokens 0; then
    head -1 $W/prompts/img-prompts.jsonl > $R/smoke-prompt.jsonl
    python3 $W/tools/genimg.py $PORT $R/smoke-prompt.jsonl $W/img $R/img-smoke.jsonl 64 > $R/genimg-smoke.txt 2>&1
    say "smoke: $(cat $R/genimg-smoke.txt) | $(python3 -c "import json; print(json.loads(open('$R/img-smoke.jsonl').readline()).get('text', '')[:200])" 2>&1)"
    grep -q '"error"' $R/img-smoke.jsonl || touch $R/smoke.done
  else say "smoke: no health ($(grep -m1 '^E ' $R/serve-smoke.log | cut -c1-200))"; fi
  down
  [ -f $R/smoke.done ] || { say "smoke failed: stopping before the reference run"; exit 1; }
fi
QWEN35_EXL3_AQ=1 ROCR_VISIBLE_DEVICES=$CARD RADIANCE_HOME=$HD timeout 1800 $RAD --model $P/K4AV.rad --tp 1 --kv-cache-dtype bf16 \
  --max-model-len 16384 --max-num-seqs 1 --host-headroom-mib 8192 --kld-ref $G --kld-out $R/kld-K4AV-on.json.part \
  > $R/kld-K4AV-on.log 2>&1 && mv $R/kld-K4AV-on.json.part.rows $R/kld-K4AV-on.json.rows && mv $R/kld-K4AV-on.json.part $R/kld-K4AV-on.json
say "kld K4AV-on: $(python3 -c "import json; j=json.load(open('$R/kld-K4AV-on.json'))['all']; print(j['kld']['mean'], j['top1_agreement'])" 2>/dev/null)"
exec 4>&-
( flock -x 4; say "ram.lock exclusive (REF)"
  run REF $HF $BF g --placement layer_offload --host-pool-mib 30000 --num-speculative-tokens 0 ) 4>$L/ram.lock
exec 4>$L/ram.lock; flock -s 4
run OFF $HD $P/K4AV.rad gas --num-speculative-tokens 0
run ON  $HD $P/K4AV.rad gs
run IQRoff $HF $IQR gs --num-speculative-tokens 0
run IQRon  $HF $IQR gs
for x in REF:OFF REF:IQRoff OFF:ON IQRoff:IQRon; do
  a=${x%%:*}; b=${x#*:}
  for k in img txt; do
    [ -f $R/$k-$a.jsonl ] && [ -f $R/$k-$b.jsonl ] && python3 $W/tools/dcmp.py $R/$k-$a.jsonl $R/$k-$b.jsonl > $R/dcmp-$k-$a-vs-$b.txt 2>&1
  done
done
exec 4>&- 5>&-
say "ALL DONE (card $CARD released)"
