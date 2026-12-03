#!/bin/bash
# fetch.sh -- #176 (w138) on box2: fresh downloads of the published containers, pinned to the HF commit, each repo in
# its own new directory, then sha256 + size into W/hf/fetch.jsonl. Restartable (hf skips finished files).
#   IQR-V4 S = iq4r-s-v4, IQR-V4 M = iq4r-v4 (StillDeadcode/qwen3.8-27b-iqr-v4); V2 4.00 (Hero422/qwen3.8-27b-exl3-v2-rad)
set -u; W=${W:-/data/q27/w138}; mkdir -p $W/hf $W/logs; exec >> $W/logs/fetch.log 2>&1
IQR=StillDeadcode/qwen3.8-27b-iqr-v4; IQRREV=${IQRREV:-e5f1b3ef70741d705a64a28b852acf3fcefcead7}
V2=Hero422/qwen3.8-27b-exl3-v2-rad; V2REV=${V2REV:-80fd5bb0c9ebe39b96d0b26ac46ef37d29c5259a}
get() {   # get REPO REV FILE DIR
  echo "$(date -u +%T) get $1@$2 $3"
  hf download "$1" "$3" README.md --revision "$2" --local-dir "$W/hf/$4" > /dev/null || { echo "FAIL $3"; return 1; }
  f=$W/hf/$4/$3
  printf '{"repo":"%s","rev":"%s","file":"%s","bytes":%s,"sha256":"%s","utc":"%s"}\n' "$1" "$2" "$3" \
    "$(stat -c %s $f)" "$(sha256sum $f | cut -c1-64)" "$(date -u +%FT%TZ)" >> $W/hf/fetch.jsonl
}
get $IQR $IQRREV qwen3.8-27b-iq4r-s-v4.rad iqr-v4
get $IQR $IQRREV qwen3.8-27b-iq4r-v4.rad iqr-v4
get $V2 $V2REV qwen3.8-27b-exl3-v2-4.00bpw.rad v2
echo "$(date -u +%T) FETCH DONE"
