#!/bin/bash
# rss247.sh OUTFILE (box2; setsid nohup ... &): every 10 s, one line per running launch247.py rank: time, MemAvailable (GB), pid, RANK, VmRSS / RssAnon /
# RssFile / RssShmem (GiB) and the run dir; stops when /data/q27/w247/rss.on is removed. Telemetry only (the host-RAM finding at 4.00).
OUT=${1:?outfile}; touch /data/q27/w247/rss.on
while [ -e /data/q27/w247/rss.on ]; do
  av=$(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo)
  for p in $(ps -eo pid,args | awk '$3 ~ /launch247\.py$/ {print $1}'); do
    r=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | awk -F= '$1 == "RANK" {print $2}')
    d=$(ps -o args= -p $p | awk '{print $4}')
    m=$(awk '/^(VmRSS|RssAnon|RssFile|RssShmem):/ {printf " %s %.2f", $1, $2/1048576}' /proc/$p/status 2>/dev/null)
    echo "$(date +%T) $av $p r$r$m $d"
  done >> $OUT
  sleep 10
done
