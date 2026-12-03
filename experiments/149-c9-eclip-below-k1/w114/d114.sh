#!/bin/bash
# d114.sh -- w114's overnight card-0 queue (w114.md: #149 C9 e_clip 0.3 below K1, #150 swj fit tokens, #151 verify
# row), gpubox. One restartable driver: every step skips finished work (outputs .part -> rename, .ok / .done markers).
#   main   g0 (G0 for w110's reused levels) -> lane 1 in the background -> prep (slices 27f + verify, METAs 2M / 4M)
#          -> lane 2 in the background -> wait; last result.txt line "D114 DONE" or "D114 STOP: ..."
#   lane 1 (card): swjre (today's 1M swj on w110's K0.5 / 1 / 1.5) -> rxrun A (K0.75, K0.25) -> rxrun B (K4, K2.5)
#          -> swj 2M (K2.5 + K4) -> swj 4M (K2.5 + K4)
#   lane 2: #149 c9 / finals / packs / mixes / hygiene / scores 27f then 27e / verdict -> #150 (same) -> #151
# Locks: card0.lock then ram.lock (shared) for card work; conv.lock + ram.lock exclusive for packs / radmix.
# Stop: touch /data/w114/STOP (steps stop at their next check; rxrun: touch /data/w114/lv/HOLD too). Rerun resumes.
set -u
: ${RXM_WORK:=/root}
A=/data/w114; CODE=$A/code; W=$CODE/experiments/149-c9-eclip-below-k1/w114; W110=$CODE/experiments/145-c9-swj-at-sub1-27b/w110; PY=/data/venv-exl3/bin/python
LV=$A/lv; LV110=/data/w110/lv; ST=4f831984
MODEL=/data/workspace/models/qwen38-27b-bf16 HESS=/root/challenge/hessians/calib CORPUS=/data/challenge/corpus/calib.jsonl GOLD=/data/challenge/golden/calib
V2=/data/release/qwen3.8-27b-exl3-v2-3.00bpw.rad V24=/data/release/qwen3.8-27b-exl3-v2-4.00bpw.rad
T=/data/swap27/tools I8=/data/install-116 H8=/data/swap27/home POOLS=$CODE/corpora/pools/pools-v3.json
export ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
RX=(env PYTHONPATH=$CODE/tools/pipeline:$A/exl3:/data/exllamav3 RXQ_RXM=$CODE RXQ_EXL3_SRC=/data/exl3frac/src $PY)
mkdir -p $A/c9 $A/fin $A/pack $A/mix $A/scores $A/logs $A/cfg $A/meta; cd $A
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a $A/result.txt; }
die() { log "$LANE STOP: $*"; touch $A/$LANE.fail; exit 1; }
stopped() { [ -f $A/STOP ] && die "STOP file"; return 0; }
waitfor() { while [ ! -e "$1" ]; do stopped; [ -f $A/lane1.fail ] && [ "$LANE" != lane1 ] && die "lane 1 failed (waiting for $1)"; sleep 120; done; }
memok() { local m i; for i in $(seq 90); do m=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo); [ $m -ge $1 ] && return 0
  stopped; [ $i = 1 ] && log "$2: MemAvailable $m GB < $1 GB, waiting"; sleep 120; done; die "MemAvailable $m GB < $1 GB for 3 h ($2)"; }
cardrun() { ( exec 5>$RXM_WORK/card0.lock; flock 5; exec 7>$RXM_WORK/ram.lock; flock -s 7; "$@" ); }
exrun() { ( exec 9>$RXM_WORK/conv.lock; flock 9; exec 7>$RXM_WORK/ram.lock; flock 7; "$@" ); }
shrun() { ( exec 7>$RXM_WORK/ram.lock; flock -s 7; "$@" ); }
TRUNK() { "${RX[@]}" -c "from rxq import mix; print(''.join(n + chr(10) for n in mix.trunk_names()), end='')"; }

# levels: k -> rxrun level dir (new: $LV, reused: $LV110) and its swj (1M today) dir
declare -A KN=([k025]=0.25 [k05]=0.5 [k075]=0.75 [k1]=1 [k15]=1.5 [k25]=2.5 [k4]=4)
lvdir() { case $1 in k05|k1|k15) echo $LV110/q27v3-159591b2-k${KN[$1]}-i8;; *) echo $LV/q27v3-$ST-k${KN[$1]}-i8;; esac; }
swjdir() { local n; n=$(basename $(lvdir $1)); case $1 in k05|k1|k15) echo $A/swjre/swj/$n;; *) echo $LV/swj/$n;; esac; }

# ------------------------------------------------------------------------------------------------------- main: g0
g0() { [ -f $A/g0.ok ] && return 0
  local r; r=$(nice -n 10 "${RX[@]}" $W/g0114.py /data/w110/code/pipeline/config/v3.toml $CODE/tools/pipeline/config/v3.toml \
      $LV110/q27v3-159591b2-k0.5-i8 $LV110/q27v3-159591b2-k1-i8 $LV110/q27v3-159591b2-k1.5-i8 2>&1 | tail -1)
  log "g0: ${r:0:600}"; [[ "$r" == "G0 PASS"* ]] || die "G0 (w110's levels cannot be reused as is: see w114.md)"
  log "g0 (c) quant code: $(cat $W/g0c.txt)"; touch $A/g0.ok; }

# ---------------------------------------------------------------------------------------------------- lane 1 (card)
swjpass() { local root=$1 meta=$2; shift 2
  "${RX[@]}" $W/swjpass114.py $W/lv114-A.json $root $meta "$@" > $A/logs/swjpass-$(basename $root).log 2>&1 \
    || die "swj pass $root ($A/logs/swjpass-$(basename $root).log)"
  log "$(tail -1 $A/logs/swjpass-$(basename $root).log)"; }
rxrun() { local tag=$1
  ( cd $A; env PYTHONPATH=$CODE/tools/pipeline $PY -m rxrun.run $W/lv114-$tag.json >> $A/logs/rxrun-$tag.out 2>&1 ) || die "rxrun $tag ($A/logs/rxrun-$tag.out)"
  for k in $2; do [ -f $(lvdir $k)/DONE ] || die "rxrun $tag: $k not DONE (held?)"; done; log "rxrun $tag done ($2)"; }
lane1() { LANE=lane1
  waitfor $A/g0.ok
  [ -f $A/swjre.ok ] || { stopped; swjpass $A/swjre /data/swj27/swj27-qad $(lvdir k05) $(lvdir k1) $(lvdir k15); touch $A/swjre.ok; }
  stopped; rxrun A "k075 k025"
  stopped; rxrun B "k4 k25"
  for n in 2m 4m; do
    [ -f $A/swj$n.ok ] && continue; stopped; waitfor $A/meta/swj114-qad$n/kld.json
    swjpass $A/swj$n $A/meta/swj114-qad$n $(lvdir k25) $(lvdir k4); touch $A/swj$n.ok
  done
  log "LANE1 DONE"; }

# ----------------------------------------------------------------------------------------------------- prep (CPU)
slices() {
  local GC=$A/golden-search27f-c GX=$A/golden-search27f-x GV=$A/golden-verify27-w114 EX=$A/excl/ledger-docs N=/data/night1105 B=xc8k-b2-c2
  [ -f $EX/kld.json ] || die "missing $EX/kld.json (made on the VM from the ledger)"
  if [ ! -f $A/excl/x-prev.json ]; then
    $PY - $A/excl/x-prev.json /data/w91/golden-search27b-x/kld.json /data/w92/golden-search27c-x/kld.json /data/w110/golden-search27d-x/kld.json \
        /data/w113/b/golden-search27e-x/kld.json <<'PY' || die "x exclusion list"
import json, sys
x = sorted({d["xdoc"] for f in sys.argv[2:] for d in json.load(open(f))["docs"]})
json.dump({"docs": [{"orig": i} for i in x]}, open(sys.argv[1], "w"))
print(len(x), "xcorp docs from earlier search slices")
PY
  fi
  for s in c:$GC:60000:11149:search v:$GV:100000:11151:verify; do IFS=: read p G tok seed pool <<< "$s"
    [ -f $G/kld.json ] && continue
    local docs; docs=$(EXCLUDE_GOLDEN=$EX POOLS=$POOLS python3 -I $CODE/corpora/pickers/calib_slice.py $CORPUS $tok 8192 $seed $pool 2> $G.slice.log) || die "calib_slice $G"
    echo "$docs" > $G.docs; rm -rf $G.part
    shrun nice -n 10 $PY -I $CODE/corpora/pickers/golden_pick.py $GOLD $CORPUS $G.part $G.jsonl $docs > $G.pick.log 2>&1 && mv $G.part $G || die "golden_pick $G"
    log "slice $(basename $G): $(cat $G.slice.log)"
  done
  if [ ! -f $GX/kld.json ]; then rm -rf $GX.part
    shrun nice -n 10 $PY -I $CODE/experiments/117-residual-block-permutation/w84/pickx84.py $N/gold/$B $N/corpora/chunks/$B.jsonl $N/gold/$B/corpus.meta.jsonl 130 11149 \
        $GX.part $GX.jsonl --exclude-orig /data/hin27/mX/kld.json --exclude-orig $A/excl/x-prev.json 2> $GX.pick.log \
      && mv $GX.part $GX && mv $GX.part.docs $GX.docs || die "pickx84 (xcorp part)"
    log "slice xcorp part: $(head -1 $GX.pick.log)"
  fi
  for g in $GC $GX $GV; do [ -f $g.summary ] || { $PY -c "import json, numpy as np; m = json.load(open('$g/kld.json')); g = np.fromfile('$g/gen.u8', np.uint8)
print('$(basename $g)', len(m['docs']), 'docs', sum(d['tokens'] for d in m['docs']), 'tokens', m['rows'], 'rows', int(g.sum()), 'scored')" > $g.summary; log "$(cat $g.summary)"; }; done
}
metas() {
  local M2=$A/meta/swj114-qad2m M4=$A/meta/swj114-qad4m
  if [ ! -f $M2/kld.json ]; then
    local add; add=$(EXCLUDE_GOLDEN=/data/swj27/swj27-qad POOLS=$POOLS python3 -I $CODE/corpora/pickers/calib_slice.py $CORPUS 1169541 4096 1 qad 2> $M2.slice.log) || die "calib_slice 2M"
    echo "$(cat /data/swj27/swj27-qad.docs) $add" > $M2.docs
    nice -n 10 $PY -I $CODE/experiments/104-swj-27b/yaqa-swj27/mkmeta.py $GOLD $M2 $(cat $M2.docs) > $M2.log 2>&1 || die "mkmeta 2M"
    log "meta 2M: $(tail -1 $M2.log) | added: $(cat $M2.slice.log)"
  fi
  if [ ! -f $M4/kld.json ]; then
    nice -n 10 $PY -I $W/mkwin114.py $GOLD $CORPUS $POOLS $M2 $M4 4194304 4 > $M4.log 2>&1 || die "mkwin 4M"
    log "meta 4M: $(tail -1 $M4.log)"
  fi
}

# ------------------------------------------------------------------------------------------------- #149: c9, finals
c9cfg() { local c=$A/cfg/v3-e3.toml; [ -f $c ] && return 0
  sed -E 's/^e_clip = 0\.5( |$)/e_clip = 0.3\1/' $CODE/tools/pipeline/config/v3.toml > $c.part
  [ "$(diff $CODE/tools/pipeline/config/v3.toml $c.part | grep -c '^[<>]')" = 2 ] || die "e3 config: not exactly one line changed"
  mv $c.part $c; log "cfg e3: $(diff $CODE/tools/pipeline/config/v3.toml $c | grep '^>')"; }
c9one() { local k=$1 L; L=$(lvdir $k)/level
  [ -f $A/c9/$k.ok ] && return 0
  waitfor $L/stamp.json; waitfor $L/c9/.done
  for arm in cur:$CODE/tools/pipeline/config/v3.toml e3:$A/cfg/v3-e3.toml; do local n=${arm%%:*} cf=${arm#*:}
    [ -f $A/c9/$k-$n/.done ] && continue
    shrun nice -n 15 "${RX[@]}" -m rxq.post c9 $L $A/c9/$k-$n --config $cf --model $MODEL --hess $HESS > $A/logs/c9-$k-$n.log 2>&1 \
      || die "c9 $k $n ($A/logs/c9-$k-$n.log)"
  done
  local r; r=$("${RX[@]}" $W110/c9g1.py $A/c9/$k-cur $L/c9 2>&1 | tail -1); log "c9 $k: ${r:0:400}"
  [[ "$r" == "G1 PASS"* ]] || die "G1 $k"
  r=$("${RX[@]}" $W110/c9e3.py $A/c9/$k-cur $A/c9/$k-e3 $L/c9 $A/c9/$k-e3x 2>&1 | tail -1); log "c9 $k e3x: $r"
  [ -f $A/c9/$k-e3x/.done ] || die "c9e3 $k"
  touch $A/c9/$k.ok; }
e3dir() { case $1 in k05|k1|k15) echo /data/w110/c9/$1-e3x;; *) echo $A/c9/$1-e3x;; esac; }
# final F of level k with scales S (comma list) -> $A/fin/NAME
apply() { local k=$1 name=$2 sc=$3 F=$A/fin/$2 D; D=$(lvdir $k)
  [ -f $F/.done ] && return 0; stopped; rm -rf $F $F.scales
  shrun nice -n 10 "${RX[@]}" -m rxq.post apply $D/level $sc $F > $A/logs/fin-$name.log 2>&1 && [ -f $F/.done ] || die "apply $name"
  log "final $name: $(tail -1 $A/logs/fin-$name.log)"; }
recipe() { local F=$A/fin/$1 R=$A/fin/$1.recipe; [ -f $R ] && return 0
  "${RX[@]}" -m rxq.mix recipe $F > $R.part 2> $A/logs/recipe-$1.log && mv $R.part $R || die "recipe $1"; }
# T final of level k: rxrun's final for new levels, apply(level, today's swj, in-job c9) for reused ones
tfinal() { local k=$1 D; D=$(lvdir $k)
  case $k in
    k05|k1|k15) waitfor $A/swjre.ok; apply $k $k-T $(swjdir $k),$D/level/c9; recipe $k-T;;
    *) waitfor $D/DONE; [ -e $A/fin/$k-T ] || ln -s $D/final $A/fin/$k-T; [ -e $A/fin/$k-T.recipe ] || cp $D/final.recipe $A/fin/$k-T.recipe;;
  esac; }

# ---------------------------------------------------------------------------------------------------------- packs
# pack P of level k: version v in T (T's recipe) | E (writers from fin/k-E) | 2m / 4m (ffn_gate_up from fin/k-v)
packone() { local n k=$1 v=$2 P=$A/pack/$1-$2.rad R=$A/pack/$1-$2.recipe RT=$A/fin/$1-T.recipe
  [ -f $P ] && return 0; stopped
  case $v in
    T) cp $RT $R; n=0;;
    E) sed -E "/(attn_output|ssm_out)\.weight /s|src=[^ ]+|src=$A/fin/$k-E|" $RT > $R; n=2;;
    *) sed -E "/ffn_gate_up\.weight /s|src=[^ ]+|src=$A/fin/$k-$v|" $RT > $R; n=1;;
  esac
  [ "$(diff $RT $R | grep -c '^>')" = $n ] || die "recipe $k-$v: not $n changed rules"
  local reuse=""; [ $v = T ] || { packone $k T; reuse="--reuse $A/pack/$k-T.rad"; }
  local try; for try in 1 2; do [ -f $P ] && break; memok 24 "pack $k-$v"
  exrun bash -c "cd /workspace; s0=\$(date +%s); rm -f $P.part
    RADIANCE_HOME=$H8 RADIANCE_HOST_DEVICES=1 nice $T/memguard.sh 2500 $I8/bin/rad-convert models/qwen38-27b-bf16 --recipe $R \
      --set quantization_config.quant_method=exl3 $reuse -o $P.part > $A/logs/conv-$k-$v.log 2>&1 && mv $P.part $P
    echo \"\$(date -u +%H:%M:%S) pack $k-$v rc=\$? \$(( \$(date +%s) - s0 ))s\" >> $A/result.txt"
  [ -f $P ] || { rm -f $P.part; cp $A/logs/conv-$k-$v.log $A/logs/conv-$k-$v.try$try.log; log "pack $k-$v try $try failed"; }; done
  [ -f $P ] || die "pack $k-$v FAIL ($A/logs/conv-$k-$v.log)"; }

# ---------------------------------------------------------------------------------------------------------- mixes
# tags: u<k>-<c|e> (uniform, C9 cur / e3), sp-<c9@0.5><c9@1.5> (even K0.5 / odd K1.5), k25-<N> / k4-<N> (swj N tokens)
wpack() { local k=$1 c=$2 n=$3   # level, version (T / E / 2m / 4m), weight name
  case $c in
    E) case $n in *attn_output*|*ssm_out*) echo $A/pack/$k-E.rad;; *) echo $A/pack/$k-T.rad;; esac;;
    2m|4m) case $n in *ffn_gate_up*) echo $A/pack/$k-$c.rad;; *) echo $A/pack/$k-T.rad;; esac;;
    *) echo $A/pack/$k-T.rad;;
  esac; }
ver() { [ $1 = e ] && echo E || echo T; }
mixfile() { local tag=$1
  TRUNK | while read n; do local l=$(echo $n | cut -d. -f2)
    case $tag in
      u*) local k=k${tag:1}; k=${k%-*}; echo "$n $(wpack $k $(ver ${tag##*-}) $n)";;
      sp-*) if [ $((l % 2)) = 0 ]; then echo "$n $(wpack k05 $(ver ${tag:3:1}) $n)"; else echo "$n $(wpack k15 $(ver ${tag:4:1}) $n)"; fi;;
      k25-*|k4-*) local k=${tag%-*} v=${tag#*-}; [ $v = 1m ] && v=T; echo "$n $(wpack $k $v $n)";;
    esac; done; }
mixone() { local tag=$1 M=$A/mix/mix-$1.rad base=$V2
  [ -f $M ] && [ -f $A/mix/census-$tag.ok ] && return 0; stopped; memok 8 "mix $tag"
  case $tag in k4-*) base=$V24;; esac
  mixfile $tag > $A/mix/$tag.mix
  [ "$(wc -l < $A/mix/$tag.mix)" = 336 ] && ! grep -q ' $' $A/mix/$tag.mix || die "mixfile $tag"
  exrun bash -c "rm -f $M.part; $T/radmix $M.part $base $A/mix/$tag.mix > $A/logs/radmix-$tag.log 2>&1 && mv $M.part $M" || die "radmix $tag"
  $PY -I $T/census.py $M --mix $A/mix/$tag.mix --base $base > $A/mix/census-$tag.txt 2>&1 || die "census $tag ($A/mix/census-$tag.txt)"
  case $tag in
    u*) local k=k${tag:1}; k=${k%-*}; grep -qE "exl3i  *${KN[$k]}  *mul1i8 *f16  *336 " $A/mix/census-$tag.txt || die "$tag: not 336 exl3i K${KN[$k]}";;
    sp-*) grep -qE "exl3i  *0.5  *mul1i8 *f16  *160 " $A/mix/census-$tag.txt && grep -qE "exl3i  *1.5  *mul1i8 *f16  *176 " $A/mix/census-$tag.txt || die "$tag: splice census";;
    k*) local k=${tag%-*}; grep -qE "exl3i  *${KN[$k]}  *mul1i8 *f16  *336 " $A/mix/census-$tag.txt || die "$tag: not 336 exl3i K${KN[$k]}";;
  esac
  touch $A/mix/census-$tag.ok; log "mix $tag ready, $($PY -c "import os; print(f'{os.path.getsize(\"$M\") * 8 / 26895998464:.4f} bpw')")"; }

# ------------------------------------------------------------------------------------------------------------ hyg
tref() { case $1 in u*) echo ${1%-*}-c;; sp-*) echo sp-cc;; k25-*) echo k25-1m;; k4-*) echo k4-1m;; esac; }
armfam() { case $1 in k25-*|k4-*) echo ffn_gate,ffn_up;; *) echo attn_output,ssm_out;; esac; }
hygone() { local t=$1 r; r=$(tref $1); local f=$A/mix/hyg-$t
  [ $t = $r ] || [ -f $f.ok ] || [ -f $A/mix/$t.same ] && return 0
  nice -n 10 "${RX[@]}" -m rxq.pairs mixes $A/mix/mix-$t.rad $A/mix/mix-$r.rad --arm $(armfam $t) --planes svh > $f.txt 2>&1
  local x=$(tail -1 $f.txt); log "hygiene $t vs $r: ${x:0:300}"
  if [[ "$x" == "PAIR OK"* ]]; then touch $f.ok
  elif [ "$(grep -c '^MISMATCH' $f.txt)" = 1 ] && grep -q '^MISMATCH the arm is identical too' $f.txt; then
    echo $r > $A/mix/$t.same; log "hygiene $t: identical to $r (no-op arm: scored as $r)"
  else die "hygiene $t"; fi; }

# ---------------------------------------------------------------------------------------------------------- score
gold() { case $1 in f) echo $A/golden-search27f-$2;; e) echo /data/w113/b/golden-search27e-$2;; v) echo $A/golden-verify27-w114;; esac; }
score1() { local tag=$1 s=$2 p=${3:-} G o model=$A/mix/mix-$1.rad; G=$(gold $s $p); o=$A/scores/$tag-$s${p:+-$p}
  [ $tag = v2-300 ] && model=$V2
  [ -f $A/mix/$tag.same ] && return 0
  [ -f $o.json.rows ] && return 0; stopped; memok 6 "score $tag"
  cardrun bash -c "s0=\$(date +%s); RADIANCE_HOME=$H8 $I8/bin/radiance --model $model --tp 1 --kv-cache-dtype bf16 \
      --max-model-len 16384 --max-num-seqs 1 --host-headroom-mib 8192 --kld-ref $G --kld-out $o.json.part > $A/logs/score-$tag-$s$p.log 2>&1; rc=\$?
    [ \$rc = 0 ] && [ -f $o.json.part.rows ] && mv $o.json.part.rows $o.json.rows && mv $o.json.part $o.json
    echo \"\$(date -u +%H:%M:%S) score $tag-$s$p rc=\$rc \$(( \$(date +%s) - s0 ))s\" >> $A/result.txt"
  [ -f $o.json.rows ] || die "score $tag-$s$p FAIL ($A/logs/score-$tag-$s$p.log)"; }
same() { [ -f $A/mix/$1.same ] && for s in f e; do for p in x c; do [ -e $A/scores/$1-$s-$p.json.rows ] || ln -s $A/scores/$(cat $A/mix/$1.same)-$s-$p.json.rows $A/scores/$1-$s-$p.json.rows 2>/dev/null; done; done; return 0; }
verdict() { nice -n 10 $PY $W/verdict114.py $A $1 > $A/verdict$1.txt.part 2>&1 && mv $A/verdict$1.txt.part $A/verdict$1.txt || die "verdict $1"
  log "verdict $1: $(tail -1 $A/verdict$1.txt)"; }

# ---------------------------------------------------------------------------------------------------------- parts
M149="u05-c u05-e u1-c u1-e sp-cc sp-ec sp-ee u075-c u075-e u025-c u025-e"
p149() { [ -f $A/p149.ok ] && return 0
  c9cfg
  for k in k05 k1 k15; do tfinal $k; apply $k $k-E $(swjdir $k),$(e3dir $k); done
  for k in k05 k1; do packone $k T; packone $k E; done; packone k15 T; packone k15 E
  for t in u05-c u05-e u1-c u1-e sp-cc sp-ec sp-ee; do mixone $t; hygone $t; done
  for t in u05-c u05-e u1-c u1-e sp-cc sp-ec sp-ee; do for p in x c; do score1 $t f $p; done; done
  for k in k075 k025; do c9one $k; tfinal $k; apply $k $k-E $(swjdir $k),$(e3dir $k); packone $k T; packone $k E
    for v in c e; do mixone u${k#k}-$v; hygone u${k#k}-$v; done
    for v in c e; do for p in x c; do score1 u${k#k}-$v f $p; done; done; done
  for t in $M149; do same $t; done; verdict 149
  for t in $M149; do for p in x c; do score1 $t e $p; done; done
  for t in $M149; do same $t; done; verdict 149; touch $A/p149.ok; }
p150() { [ -f $A/p150.ok ] && return 0
  for k in k25 k4; do tfinal $k; packone $k T; mixone $k-1m; done
  for n in 2m 4m; do waitfor $A/swj$n.ok
    for k in k25 k4; do apply $k $k-$n $A/swj$n/swj/$(basename $(lvdir $k)),$(lvdir $k)/level/c9; packone $k $n; mixone $k-$n; hygone $k-$n; done; done
  for t in k25-1m k25-2m k25-4m k4-1m k4-2m k4-4m; do for p in x c; do score1 $t f $p; done; done
  verdict 150; touch $A/p150.ok; }
p151() { [ -f $A/p151.ok ] && return 0
  score1 v2-300 v; score1 k25-1m v; verdict 151; touch $A/p151.ok; }
lane2() { LANE=lane2; p149; p150; p151; log "LANE2 DONE"; }

# ----------------------------------------------------------------------------------------------------------- main
LANE=main; rm -f $A/lane1.fail $A/lane2.fail $A/main.fail
log "d114 start (pid $$)"
g0
lane1 & L1=$!
slices; metas
lane2 & L2=$!
wait $L1; r1=$?; wait $L2; r2=$?
if [ $r1 = 0 ] && [ $r2 = 0 ]; then log "D114 DONE"; else log "D114 STOP: lane1 rc $r1, lane2 rc $r2"; fi
