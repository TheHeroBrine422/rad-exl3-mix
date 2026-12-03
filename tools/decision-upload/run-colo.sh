#!/bin/bash
# run-colo.sh [FILE...]: on colo, per container in models.tsv: convert to IQ8R (skipped when rad/FILE exists), then a CPU check
# (serve with libavx, send the smallest reference-covered subset, compare to the release's own code). Restartable: outputs are
# written .part then renamed; a model with chk/FILE.json is done.
cd /data/work/w255 || exit 1
export RADIANCE_HOME=/data/work/w255/radiance_home
PORT=8260
RECIPE=/data/work/w255/iq8r.recipe
want="$*"
grep -v '^#' models.tsv | while IFS=$'\t' read -r folder file repo tpl ref sets lic; do
  [ -n "$want" ] && ! echo " $want " | grep -q " $file " && continue
  src=hf/${repo//\//_}
  [ -e "$src/.dl_done" ] || [ -L "$src" ] || { echo "SKIP $file: no source yet"; continue; }
  if [ ! -f rad/$file ]; then
    targs=(); [ "$tpl" != "-" ] && targs=(--set decision.readout.template=$tpl)
    echo "CONVERT $file $(date)"
    nice -n 5 ./bin/rad-convert $src -o rad/$file.part --arch readout --set decision.type=readout "${targs[@]}" \
        --recipe $RECIPE --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128 \
        > logs/conv-$file.log 2>&1 && mv rad/$file.part rad/$file || { echo "CONVERT FAILED $file"; continue; }
    rm -f rad/$file.part.journal
  fi
  [ -f chk/$file.json ] && continue
  python3 pick.py /data/work/w249/$ref sub-$file.json $sets > logs/pick-$file.log 2>&1 || { echo "PICK FAILED $file"; continue; }
  echo "CHECK $file $(cat logs/pick-$file.log) $(date)"
  cat > cfg-$PORT.yaml <<YAML
server:
  host: 127.0.0.1
  port: $PORT
models:
  m:
    model: /data/work/w255/rad/$file
    tp: 1
    max-model-len: 16384
    max-num-seqs: 8
    max-num-batched-tokens: 16384
YAML
  : > logs/serve-$file.log
  (RADIANCE_LOG=debug setsid nohup nice -n 5 ./bin/radiance --config cfg-$PORT.yaml > logs/serve-$file.log 2>&1 < /dev/null &)
  for i in $(seq 600); do sleep 2; grep -q "listening\|^E " logs/serve-$file.log && break; done
  python3 runcheck.py http://127.0.0.1:$PORT sub-$file.json /data/work/w249/$ref logs/serve-$file.log chk/$file.json $file 2>&1 | tail -3
  pkill -x -f "^./bin/radiance --config cfg-$PORT.yaml" || true
  sleep 3
done
echo "RUN DONE $(date)"
