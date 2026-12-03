#!/bin/bash
[ -f "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}" ] && . "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}"   # BOX2_HOST/PORT, ICEMAN_*, THOR_LAN_*, SSH_KEY (machine-local, not in git)
# collect217.sh -- (VM) copy #217's small raw results from box2 /data/q27/w217 into data/qad217/: scores/*.json (radiance --kld-out summaries; the per-row .rows files stay
# on box2), per-arm run logs (train.jsonl, fixed.jsonl, plan.json, run.log), run217.log / q217.log, the job lists.
D=/workspace/rad-exl3-mix/data/qad217; mkdir -p $D/scores $D/runs
SSH="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=120 -i $SSH_KEY -p $BOX2_PORT root@$BOX2_HOST"
$SSH 'cd /data/q27/w217; tar cf - scores/*.json run217.log q217.log jobs217.txt q217-card*.txt pre217-card*.txt fin217-card*.txt $(for a in runs/*; do for f in train.jsonl fixed.jsonl plan.json run.log; do [ -e $a/$f ] && echo $a/$f; done; done) 2>/dev/null' | tar xf - -C $D
du -sh $D; ls $D/scores | wc -l
