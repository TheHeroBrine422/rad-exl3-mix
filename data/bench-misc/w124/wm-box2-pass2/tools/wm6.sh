#!/bin/bash
# wm6.sh -- w124 #164 scope addition 3 on box2: vision + DFlash2 in qwen35_exl3 (8afc1fc, home-dev3), end to end.
# Restartable: units skip when their output exists. Log /data/q27/w124/logs/wm6.log.
#   pack K4AV (conv.lock + ram.lock exclusive, --no-error, home-dev3: our arch maps the tower and the drafter): wm5's
#     K4A (k4.125 trunk, act a8g128 on the 336 trunk weights, bf16 head) + the vision tower (bf16, as the checkpoint) +
#     incoai/Qwen3.8-27B-DFlash2 (rev 015e795) by --draft-model, its linears MXFP4 and its 2-bit head as IQR-V4 S's
#     recipe makes them. rad-info: the tower's and the drafter's bytes.
#   one card (first free 3, 0, 1, 2), servers at --mm-max-patches 4096, each request greedy:
#     REF  stock radiance (frozen install + home) on the bf16 checkpoint as it stands, --placement layer_offload (54 GB
#          of weights on a 32 GB card; ram.lock EXCLUSIVE while it pins host memory), spec off: genimg (9 image
#          prompts, 96 tokens, top-20) + gen.py (the 16 text prompts, C 1, 128 tokens)
#     OFF  K4AV dev3, spec off (--num-speculative-tokens 0): genimg, gen.py C 1, ask.sh (text sanity), dstep C 1 / 4
#          short + C 1 8k, /metrics
#     ON   K4AV dev3, spec on (the drafter's depth 7): genimg, gen.py C 1, dstep, /metrics (acceptance)
#     IQR  IQR-V4 S (stock), spec off then on: genimg + gen.py (spec off), dstep + /metrics both
#   dcmp: REF vs OFF and REF vs IQR on images and text (the port's KL beside the trunk's own); OFF vs ON (temp-0
#   identity of speculation), IQR off vs on.
W=/data/q27/w124; Q=/data/q27; RAD=$Q/rad/install/bin/radiance; CONV=$Q/rad/install/bin/rad-convert; INFO=$Q/rad/install/bin/rad-info
HF=$Q/rad/home; HD=$W/home-dev3; P=$W/packs5; R=$W/res6; L=$Q/locks
BF=$Q/models/qwen38-27b-bf16; DF=$W/models/Qwen3.8-27B-DFlash2; IQR=$W/ref/qwen3.8-27b-iq4r-s-v4.rad
mkdir -p $R
ulimit -n 65536
exec >> $W/logs/wm6.log 2>&1
say() { echo "$(date -u +%T) $*"; }
say "start (pid $$)"
while [ ! -d $HD ]; do say "waiting for $HD"; sleep 60; done
while [ ! -f $P/K4A.rad ]; do say "waiting for wm5's K4A"; sleep 60; done

# the recipe: K4A's + the drafter's lines (IQR-V4 S's, rad-info --recipe)
{ cat $W/recipes/K4A.recipe; cat <<'EOF'
dflash.draft_head.weight rtn codes=u2 zero=u8 group=128 scale=f16 rule=search
dflash.fc.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.attn_q.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.attn_k.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.attn_v.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.attn_output.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.ffn_gate_up.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.ffn_down.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
EOF
} > $W/recipes/K4AV.recipe
ACTSET=()
for l in $(seq 0 63); do
  if [ $((l % 4)) = 3 ]; then ws="attn_qg attn_k attn_v attn_output"; else ws="ssm_qkv ssm_z ssm_out"; fi
  for w in $ws ffn_gate_up ffn_down; do ACTSET+=(--set "exl3.act.blk.$l.$w.weight=a8g128"); done
done
if [ ! -f $P/K4AV.rad ]; then
  rm -f $P/K4AV.rad.part
  say "pack K4AV: waiting for conv.lock + ram.lock (exclusive)"
  ( flock -x 7; flock -x 6; say "pack K4AV: start"
    cd $Q && RADIANCE_HOME=$HD RADIANCE_HOST_DEVICES=1 nice -n 10 $CONV models/qwen38-27b-bf16 --draft-model $DF \
      --recipe $W/recipes/K4AV.recipe --set quantization_config.quant_method=exl3 "${ACTSET[@]}" --no-error \
      -o $P/K4AV.rad.part > $W/logs/pack6-K4AV.log 2>&1 && mv $P/K4AV.rad.part $P/K4AV.rad
    say "pack K4AV: rc $? $(ls -la $P/K4AV.rad 2>/dev/null | awk '{print $5}')"
  ) 7>$L/conv.lock 6>$L/ram.lock
fi
[ -f $P/K4AV.rad ] || { say "no K4AV"; exit 1; }
[ -f $R/info-K4AV.txt ] || $INFO $P/K4AV.rad > $R/info-K4AV.txt 2>&1
say "K4AV: $(grep -c ' v\.' $R/info-K4AV.txt) v. lines, $(grep -c ' dflash\.' $R/info-K4AV.txt) dflash. lines"

up() {   # up TAG HOME MODEL MAXLEN SEQS [radiance args]
  local t=$1 h=$2 m=$3 ml=$4 ns=$5 i=0; shift 5
  PORT=$((8124 + CARD))
  ROCR_VISIBLE_DEVICES=$CARD RADIANCE_HOME=$h $RAD --model $m --tp 1 --kv-cache-dtype bf16 --max-model-len $ml \
    --max-num-seqs $ns --mm-max-patches 4096 --host 127.0.0.1 --port $PORT "$@" > $R/serve-$t.log 2>&1 &
  SP=$!
  while [ $i -lt 1800 ] && ! curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null; do sleep 3; i=$((i + 3)); kill -0 $SP 2>/dev/null || break; done
  curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null
}
down() { kill $SP 2>/dev/null; wait $SP 2>/dev/null; }
run() {   # run TAG HOME MODEL WHAT [radiance args]; WHAT: g (genimg + gen) / s (dstep + metrics) / a (ask)
  local t=$1 h=$2 m=$3 wh=$4; shift 4
  [ -f $R/$t.done ] && return 0
  say "serve $t"
  if up $t $h $m 12288 4 "$@"; then
    case $wh in *g*)
      python3 $W/tools/genimg.py $PORT $W/prompts/img-prompts.jsonl $W/img $R/img-$t.jsonl 96 > $R/genimg-$t.txt 2>&1
      python3 $W/tools/gen.py $PORT $W/prompts/gen-prompts.jsonl $R/txt-$t.jsonl 1 > /dev/null 2>&1 ;; esac
    case $wh in *a*) bash $W/tools/ask.sh $PORT ctx8k > $R/ask-$t.txt 2>&1 ;; esac
    case $wh in *s*)
      P=$PORT PROMPT=$W/prompts/short.txt LEVELS="1 4" bash $W/tools/dstep.sh > $R/dstep-$t-short.txt 2>&1
      P=$PORT PROMPT=$W/prompts/ctx8k.txt LEVELS="1" bash $W/tools/dstep.sh > $R/dstep-$t-8k.txt 2>&1 ;; esac
    curl -s -m 10 http://127.0.0.1:$PORT/metrics > $R/metrics-$t.txt
    touch $R/$t.done
  else say "serve $t: no health ($(grep -m1 '^E ' $R/serve-$t.log | cut -c1-200))"; fi
  down
}

# one card for w124 (lead): wm5's session first
while ! grep -q "ALL DONE" $W/logs/wm5.log; do sleep 60; done
while :; do
  for c in 3 0 1 2; do
    exec 5>$L/card$c.lock
    if flock -n 5; then CARD=$c; break 2; fi
    exec 5>&-
  done
  sleep 30
done
say "card $CARD"
# REF: bf16 with layer offload pins host memory: ram.lock exclusive for it alone
( flock -x 4; say "ram.lock exclusive (REF)"
  run REF $HF $BF g --placement layer_offload --num-speculative-tokens 0 ) 4>$L/ram.lock
exec 4>$L/ram.lock; flock -s 4
say "ram.lock shared"
run OFF $HD $P/K4AV.rad gas --num-speculative-tokens 0
run ON  $HD $P/K4AV.rad gs
run IQRoff $HF $IQR gs --num-speculative-tokens 0
run IQRon  $HF $IQR s
for x in REF:OFF REF:IQRoff OFF:ON; do
  a=${x%%:*}; b=${x#*:}
  for k in img txt; do
    [ -f $R/$k-$a.jsonl ] && [ -f $R/$k-$b.jsonl ] && python3 $W/tools/dcmp.py $R/$k-$a.jsonl $R/$k-$b.jsonl > $R/dcmp-$k-$a-vs-$b.txt 2>&1
  done
done
exec 4>&- 5>&-
say "ALL DONE (card $CARD released)"
