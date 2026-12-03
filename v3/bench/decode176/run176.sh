#!/bin/bash
# run176.sh [prep|bench|prof|bw|all] -- #176 (w138) fresh end-to-end decode benchmark on box2, one card (CARD, HIP index,
# default 2 = rocm-smi GPU[3-CARD]), held under its lock for every GPU step. Restartable: every unit skips when its
# output exists (res/<row>.done, packs/*.rad, res/prof-*.log, res/bw.json).
#   prep   (= mixes + df) V3 packs that need building on box2 (radmix of the ds8 packs with w136's R16 heads; a K4.125 + R16 + DFlash2
#          pack by rad-convert from the same ladder level) and rad-info -v of every container
#   bench  ROWS (rows.txt: TAG BUILD PACK SPEC): radiance server as a user runs it (README line: --tp 1 --max-num-seqs 8,
#          here --kv-cache-dtype bf16 --max-model-len 40960), bench.py over the OpenAI chat API: batch 1, greedy,
#          512 tokens, contexts 0 / 4k / 16k / 32k, 2 warmups + 5 runs; rocm-smi snapshots before / after and a 2-s
#          sampler during the row, KFD processes on the card, the server's VRAM budget
#   prof   --profile-ops at 4k context, two servers per model: prefill only (max_tokens 1) and prefill + 512 decode;
#          profsum176.py takes the difference (decode only)
#   bw     bw.py (torch D2D copy / read / write) on the card
#   multi LIST   many packs in one run (w139's decode-timing tool): LIST lines TAG BUILD PACK SPEC, PACK = a key above or
#          a .rad path; env REPS (rounds, default 1; round r > 1 tags TAG.rN, rows interleaved within a round),
#          CTXS (default 0,4k,16k,32k), WARM / RUNS (2 / 5), PROF=1 (also --profile-ops at 4k + profsum176.py per-op
#          jsonl: res/ops-TAG.jsonl). Same card / lock / rocm-smi snapshots as bench.
# Logs: W/logs/run176.log; results W/res/ (jsonl per row); copy back with fetchback in the README.
set -u; W=${W:-/data/q27/w138}; Q=/data/q27; C=${CARD:-2}; SI=$((3 - C)); PORT=${PORT:-8176}
R=$W/res; P=$W/packs; T=$W/tools; L=$Q/locks; PY=$Q/venv/bin/python
mkdir -p $R $P $W/logs; exec >> $W/logs/run176.log 2>&1; ulimit -n 65536
say() { echo "$(date -u +%T) $*"; }
declare -A BIN=([stock]=$W/stock117/install/bin/radiance [rad10]=$Q/rad10/install/bin/radiance [perf]=$Q/rad10-perf/install/bin/radiance)
declare -A RH=([stock]=$W/stock117/home [rad10]=$Q/rad10/home [perf]=$Q/rad10-perf/home)
# V3 packs run with A8 prefill (act a8g128 on the 336 trunk linears, as the release / search mixes: radmix "act" lines);
# batch-1 decode (M < 512) runs the same f16-activation GEMV either way (-f16 keys: the ladder packs as packed, a check)
declare -A PK=(
  [iqr-s]=$W/hf/iqr-v4/qwen3.8-27b-iq4r-s-v4.rad [iqr-m]=$W/hf/iqr-v4/qwen3.8-27b-iq4r-v4.rad
  [v2-4.00]=$W/hf/v2/qwen3.8-27b-exl3-v2-4.00bpw.rad
  [v3-k4.125-bf16]=$P/v3-k4.125-bf16-a8.rad [v3-k4.125-r16]=$P/v3-k4.125-r16k4-a8.rad
  [v3-k4.125-r16-df]=$P/v3-k4.125-r16k4-df2-a8.rad
  [v3-k2.5-bf16]=$P/v3-k2.5-bf16-a8.rad [v3-k2.5-r16]=$P/v3-k2.5-r16k2.5-a8.rad [v3-k6-bf16]=$P/v3-k6-bf16-a8.rad
  [v3-k4.125-bf16-f16]=$P/q27v3-144dd6e1-k4.125-i8-s6c57a3d1.rad [v3-k4.125-r16-f16]=$P/v3-k4.125-r16k4.rad
  [v3-k2.5-bf16-f16]=$P/q27v3-144dd6e1-k2.5-i8-s6c57a3d1.rad [v3-k6-bf16-f16]=$P/q27v3-144dd6e1-k6-i8.rad
  [v3-k4.125-r16-df-f16]=$P/v3-k4.125-bf16-df2.rad)
hasdraft() { case $1 in iqr-*|*-df|*iq4r*|*df2*) return 0;; *) return 1;; esac; }
smi() { rocm-smi -d $SI --showtemp --showclocks --showpower --showmaxpower --showuse --showmeminfo vram --json 2>/dev/null; }
pids() { rocm-smi --showpids 2>/dev/null | awk -v g=$C '$3 == g'; }   # KFD's GPU column is the HIP index

mixit() { [ -f $2 ] && return 0; [ -f $1 ] || return 0; ( flock -s 6; $Q/tools/radmix $2.part $1 $3 > $2.log 2>&1 && mv $2.part $2; say "mix $(basename $2): $(tail -n 1 $2.log)" ) 6>$L/ram.lock; }

prep() {
  local A4=$W/donors/A4.rad A25=$W/donors/A2.5.rad
  mkdir -p $W/donors $W/recipes
  # w136's packs whose output.weight is the real R16 head (R16s003 K4 / K2.5, mul1i8, rows=r16); copied, w136 may clean up
  for f in A4 A2.5; do [ -f $W/donors/$f.rad ] || cp /data/q27/w136/packs/$f.rad $W/donors/$f.rad; done
  echo "output.weight $A4" > $W/recipes/r16k4.mix; echo "output.weight $A25" > $W/recipes/r16k2.5.mix
  mixit ${PK[v3-k4.125-bf16-f16]} ${PK[v3-k4.125-r16-f16]} $W/recipes/r16k4.mix
  mixit ${PK[v3-k2.5-bf16-f16]} ${PK[v3-k2.5-r16]%-a8.rad}.rad $W/recipes/r16k2.5.mix
  # A8: "act W a8g128" for every trunk linear (W/recipes/trunk336.txt: rad-info -v's exl3i blk.* weights)
  sed 's/^/act /; s/$/ a8g128/' $W/recipes/trunk336.txt > $W/recipes/a8.mix
  cat $W/recipes/r16k4.mix $W/recipes/a8.mix > $W/recipes/r16k4-a8.mix; cat $W/recipes/r16k2.5.mix $W/recipes/a8.mix > $W/recipes/r16k2.5-a8.mix
  mixit ${PK[v3-k4.125-bf16-f16]} ${PK[v3-k4.125-bf16]} $W/recipes/a8.mix
  mixit ${PK[v3-k4.125-bf16-f16]} ${PK[v3-k4.125-r16]} $W/recipes/r16k4-a8.mix
  mixit ${PK[v3-k2.5-bf16-f16]} ${PK[v3-k2.5-bf16]} $W/recipes/a8.mix
  mixit ${PK[v3-k2.5-bf16-f16]} ${PK[v3-k2.5-r16]} $W/recipes/r16k2.5-a8.mix
  mixit ${PK[v3-k6-bf16-f16]} ${PK[v3-k6-bf16]} $W/recipes/a8.mix
  say "MIXES DONE"
}

prep_df() {
  # the drafter pack: the same level + incoai/Qwen3.8-27B-DFlash2 at IQR-V4 S's drafter recipe (w124 K4AV), bf16 head;
  # then radmix: the R16 K4 head from the A4 donor + the A8 act lines (w136's head source dir is gone)
  local LV=$W/levels/q27v3-144dd6e1-k4.125-i8 DF=$Q/w124/models/Qwen3.8-27B-DFlash2 n=${PK[v3-k4.125-r16-df-f16]}
  if [ ! -f $n ]; then
    { sed "s#src=$Q/ladder/#src=$W/levels/#" $LV/final.recipe
      grep '^dflash\.' $Q/w124/recipes/K4AV.recipe; } > $W/recipes/k4.125-r16k4-df2.recipe
    ( flock -x 7; flock -x 6; say "pack df2: start"
      cd $Q && RADIANCE_HOME=$Q/rad10-perf/home-pack RADIANCE_HOST_DEVICES=1 nice -n 10 $Q/rad10-perf/install/bin/rad-convert --no-error \
        models/qwen38-27b-bf16 --recipe $W/recipes/k4.125-r16k4-df2.recipe --draft-model $DF --set quantization_config.quant_method=exl3 \
        -o $n.part > $n.log 2>&1 && mv $n.part $n
      say "pack df2: rc $? $(stat -c %s $n 2>/dev/null)" ) 7>$L/conv.lock 6>$L/ram.lock
  fi
  mixit $n ${PK[v3-k4.125-r16-df]} $W/recipes/r16k4-a8.mix
}

info() {
  for k in "${!PK[@]}"; do
    [ -f ${PK[$k]} ] && [ ! -s $R/info-$k.txt ] && RADIANCE_HOME=${RH[perf]} $Q/rad10-perf/install/bin/rad-info -v ${PK[$k]} > $R/info-$k.txt 2>&1
  done
  say "PREP DONE"
}

up() {   # up TAG BUILD PACK [args]: start the server, wait for /health
  local t=$1 b=$2 m=$3 i=0; shift 3
  ROCR_VISIBLE_DEVICES=$C RADIANCE_HOME=${RH[$b]} ${BIN[$b]} --model $m --tp 1 --kv-cache-dtype bf16 --max-model-len 40960 \
    --max-num-seqs 8 --host 127.0.0.1 --port $PORT "$@" > $R/serve-$t.log 2>&1 &
  SP=$!; T0=$(date +%s.%N)
  while [ $i -lt 900 ] && ! curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null; do sleep 1; i=$((i + 1)); kill -0 $SP 2>/dev/null || break; done
  curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null && LOADS=$(awk -v a=$(date +%s.%N) -v b=$T0 "BEGIN{printf \"%.1f\", a - b}")
}
down() { kill $SP 2>/dev/null; wait $SP 2>/dev/null; }
sampler() { while :; do echo "{\"t\":$(date +%s.%N),\"load\":\"$(cut -d' ' -f1-3 /proc/loadavg)\",\"smi\":$(smi)}"; sleep 2; done; }

row() {   # row TAG BUILD PACKKEY SPEC(on|off)
  local t=$1 b=$2 k=$3 sp=$4 m=${PK[$3]:-$3} args=()
  [ -f $R/$t.done ] && return 0
  [ -f $m ] || { say "row $t: no pack $m"; return 0; }
  [ -x ${BIN[$b]} ] || { say "row $t: no build $b"; return 0; }
  [ $sp = off ] && hasdraft $k && args=(--num-speculative-tokens 0)
  ( flock 5; flock -s 6
    say "row $t: $b $(basename $m) spec $sp ${args[*]}"
    rm -f $R/$t.jsonl $R/$t.jsonl.part; echo "{\"pre\":$(smi),\"pids\":\"$(pids | tr -s ' \t' ' ')\",\"utc\":\"$(date -u +%FT%TZ)\"}" > $R/smi-$t-pre.json
    if up $t $b $m "${args[@]}"; then
      echo "{\"loaded\":$(smi),\"load_s\":$LOADS}" > $R/smi-$t-loaded.json
      sampler > $R/smi-$t.jsonl & SMP=$!
      meta=$(printf '{"build":"%s","bin":"%s","home":"%s","pack":"%s","pack_bytes":%s,"spec":"%s","args":"%s","card_hip":%s,"card_bus":"%s"}' \
        $b ${BIN[$b]} ${RH[$b]} $(basename $m) $(stat -c %s $m) $sp "${args[*]}" $C "$(rocm-smi -d $SI --showbus 2>/dev/null | awk '/^GPU.*PCI Bus/ {print $NF}')")
      python3 -I $T/bench.py --port $PORT --prompts $W/prompts --out $R/$t.jsonl.part --tag $t --server-log $R/serve-$t.log \
        --ctx ${CTXS:-0,4k,16k,32k} --warm ${WARM:-2} --runs ${RUNS:-5} --meta "$meta" > $R/bench-$t.txt 2>&1 && mv $R/$t.jsonl.part $R/$t.jsonl
      kill $SMP; wait $SMP 2>/dev/null
      echo "{\"post\":$(smi),\"pids\":\"$(pids | tr -s ' \t' ' ')\",\"utc\":\"$(date -u +%FT%TZ)\"}" > $R/smi-$t-post.json
      down
      [ -f $R/$t.jsonl ] && touch $R/$t.done
      say "row $t: $(tail -n 1 $R/bench-$t.txt)"
    else down; say "row $t: no health ($(grep -m1 '^E ' $R/serve-$t.log | cut -c1-200))"; fi
  ) 5>$L/card$C.lock 6>$L/ram.lock
}

prof() {   # prof TAG BUILD PACKKEY: --profile-ops at 4k, prefill only (G1) and prefill + 512 decode (G512)
  local t=$1 b=$2 k=$3 m=${PK[$3]:-$3} args=(--profile-ops)
  hasdraft $k && args+=(--num-speculative-tokens 0)
  [ -f $m ] || return 0
  for g in 1 512; do
    [ -f $R/prof-$t-g$g.done ] && continue
    ( flock 5; flock -s 6; say "prof $t g$g"
      if up prof-$t-g$g $b $m "${args[@]}"; then
        python3 -I $T/bench.py --port $PORT --prompts $W/prompts --out $R/prof-$t-g$g.jsonl --tag prof-$t-g$g --ctx 4k \
          --warm 0 --runs 1 --gen $g --server-log $R/serve-prof-$t-g$g.log > /dev/null 2>&1
        down; grep -q 'per-op timing' $R/serve-prof-$t-g$g.log && touch $R/prof-$t-g$g.done
      else down; say "prof $t g$g: no health"; fi
    ) 5>$L/card$C.lock 6>$L/ram.lock
  done
  # per-op decode breakdown (ms / step, bytes / step per tensor) for w139's fit
  [ -s $R/info-$t.txt ] || RADIANCE_HOME=${RH[perf]} $Q/rad10-perf/install/bin/rad-info -v $m > $R/info-$t.txt 2>&1
  if [ -f $R/prof-$t-g1.done ] && [ -f $R/prof-$t-g512.done ] && [ ! -s $R/ops-$t.jsonl ]; then
    python3 -I $T/profsum176.py $R $t $R/info-$t.txt --ops $R/ops-$t.jsonl > $R/profsum-$t.txt 2>&1
  fi
}

profall() { prof iqr-s.stock stock iqr-s; prof v3-k4.125-r16.perf perf v3-k4.125-r16; prof iqr-s.perf perf iqr-s
  prof v3-k4.125-bf16.perf perf v3-k4.125-bf16; prof iqr-m.stock stock iqr-m; }

bw() {
  [ -f $R/bw.json ] && return 0
  ( flock 5; flock -s 6; say "bw"; echo "$(smi)" > $R/smi-bw-pre.json
    ROCR_VISIBLE_DEVICES=$C $PY -I $T/bw.py $R/bw.json > $R/bw.txt 2>&1; echo "$(smi)" > $R/smi-bw-post.json
    say "bw: $(cat $R/bw.txt | tail -1 | cut -c1-300)" ) 5>$L/card$C.lock 6>$L/ram.lock
}

case ${1:-all} in
  prep) prep; prep_df; info ;;
  mixes) prep; info ;;
  df) prep_df; info ;;
  bench) grep -v '^#' $T/rows.txt | while read -r t b k s; do [ -n "$t" ] && row $t $b $k $s; done ;;
  prof) profall ;;
  bw) bw ;;
  multi) for r in $(seq 1 ${REPS:-1}); do
           grep -v '^#' $2 | while read -r t b k s; do
             [ -n "$t" ] || continue; [ $r -gt 1 ] && t=$t.r$r
             row $t $b $k $s; [ "${PROF:-0}" = 1 ] && [ $r = 1 ] && prof $t $b $k
           done
         done ;;
  all) prep; prep_df; info; bw; grep -v '^#' $T/rows.txt | while read -r t b k s; do [ -n "$t" ] && row $t $b $k $s; done
       profall ;;
esac
say "RUN176 $1 DONE"
