#!/bin/bash
# upload-colo.sh: on colo, create the repo (public) and upload stage/ one model folder at a time with `hf upload` (hash-resumable).
# The token is read from /data/work/w255/.hf_token (mode 600), exported only into the hf process, never printed.
cd /data/work/w255 || exit 1
export HF_TOKEN=$(cat .hf_token)
HF=/data/work/w249/venv/bin/hf
REPO=Hero422/radiance-decision-models
$HF repo create $REPO --repo-type model --public --exist-ok > logs/hf-create.log 2>&1 || { echo "create failed"; tail -3 logs/hf-create.log; exit 1; }
for d in stage/*/*/; do
  d=${d%/}; rel=${d#stage/}
  [ -f logs/up-done-${rel//\//_} ] && continue
  for try in 1 2 3 4 5; do
    echo "UPLOAD $rel try $try $(date)"
    $HF upload $REPO $d $rel --repo-type model --commit-message "Add $rel (IQ8R)" > logs/up-${rel//\//_}.log 2>&1 && { touch logs/up-done-${rel//\//_}; break; }
    tail -2 logs/up-${rel//\//_}.log
  done
done
if [ -f stage/README.md ] && [ ! -f logs/up-done-README ]; then
  $HF upload $REPO stage/README.md README.md --repo-type model --commit-message "Model card" > logs/up-README.log 2>&1 && touch logs/up-done-README
fi
echo "UPLOAD DONE $(date)"
