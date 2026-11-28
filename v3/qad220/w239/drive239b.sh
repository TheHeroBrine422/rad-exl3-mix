#!/bin/bash
# drive239b.sh  (w239 round 2, lead 11-27; box2, setsid nohup) -- after the CPU suite (cpu2) is done, take the four card locks (order 0..3; cards.log), then
# variants on fresh copies until one passes both windows (FIN25 696 -> 745, FIN30 468 -> 510), each replay in /data/q27/w239/v-<variant>/<ARM>:
#   kvfull      the w239 fix + --kv-full
#   kvfull-xs   + PYTORCH_HIP_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.9 (after a gfx1201 check: expandable segments active)
#   kvfull-xs-m + --card-mem-gb 30.5
# A window whose run.log reached its step is skipped (restartable). Releases the cards at the end. VRAM sampled to vram-b.log.
W=/data/q27/w239; D=$(dirname "$(readlink -f "$0")")
say() { echo "$(TZ=America/Chicago date '+%m-%d %-I:%M:%S %p CST') $*" >> $W/cards.log; }
while ! grep -q "^done" $W/cpu2/summary.txt 2>/dev/null; do sleep 30; done
for c in 0 1 2 3; do eval "exec {fd}>/data/q27/locks/card$c.lock"; say "b: waiting for card $c"; flock $fd; say "b: took card $c"; done
touch $W/vram.on; setsid bash $D/vram239.sh $W/vram-b.log < /dev/null > /dev/null 2>&1 &
reached() { [ -e $W/v-$1/$2/run.log ] && grep -q "\"step\": $3," $W/v-$1/$2/run.log; }
XS=expandable_segments:True,garbage_collection_threshold:0.9
xs_ok() {   # torch on gfx1201 with expandable segments: allocations work and the allocator reports them as expandable (no "not supported" warning)
  ROCR_VISIBLE_DEVICES=0 PYTORCH_HIP_ALLOC_CONF=$XS /data/q27/venv/bin/python -W error -c "
import torch; x = [torch.empty(int(2**28), dtype=torch.uint8, device='cuda') for _ in range(8)]; del x[::2]; y = torch.empty(int(2**29), dtype=torch.uint8, device='cuda')
s = torch.cuda.memory_snapshot(); print('segments', len(s), 'expandable', any(seg.get('is_expandable') for seg in s))
assert any(seg.get('is_expandable') for seg in s)" >> $W/xs-check.log 2>&1
}
variant() {   # NAME ALLOC EXTRA...: both windows; returns 0 when both reached their step
  local v=$1 al=$2; shift 2; local ok=0
  reached $v FIN25 745 || RUNS239=$W/v-$v ALLOC239=$al bash $D/run239.sh FIN25 2.50 2.5e-4 745 "$@"
  reached $v FIN25 745 || ok=1
  reached $v FIN30 510 || RUNS239=$W/v-$v ALLOC239=$al bash $D/run239.sh FIN30 3.00 1e-4 510 "$@"
  reached $v FIN30 510 || ok=1
  say "b: variant $v $([ $ok = 0 ] && echo PASS || echo FAIL)"; return $ok
}
variant kvfull "" --kv-full || {
  if xs_ok; then say "b: expandable segments OK on gfx1201"; variant kvfull-xs $XS --kv-full || variant kvfull-xs-m $XS --kv-full --card-mem-gb 30.5
  else say "b: expandable segments check FAILED (xs-check.log): kvfull-xs skipped"; variant kvfull-m "" --kv-full --card-mem-gb 30.5; fi; }
rm -f $W/vram.on; say "b: released cards 0-3"
