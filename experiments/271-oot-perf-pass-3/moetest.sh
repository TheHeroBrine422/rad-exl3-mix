#!/bin/bash
# w271 moetest.sh NAME [ARGS..] -- box2: the repo's test_moe of /data/q27/w271/build-NAME (default suite, then --mode i8) on card $CARD
# (default 2) under its lock -> logs/moetest-NAME{,-i8}.log; prints each run's last lines. Extra ARGS replace the two runs by one run with them.
CARD=${CARD:-2}
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=$CARD LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
W=/data/q27/w271; N=$1; shift; X=$W/build-$N/plugins/exl3i/test_moe; SO=$W/build-$N/radiance_home/kernels/exl3i.so
if [ $# -gt 0 ]; then flock /data/q27/locks/card$CARD.lock $X $SO "$@"; exit $?; fi
flock /data/q27/locks/card$CARD.lock $X $SO > $W/logs/moetest-$N.log 2>&1; echo "default rc=$?"; grep -v "^A \|^E " $W/logs/moetest-$N.log | tail -n 12
flock /data/q27/locks/card$CARD.lock $X $SO --mode i8 > $W/logs/moetest-$N-i8.log 2>&1; echo "i8 rc=$?"; tail -n 8 $W/logs/moetest-$N-i8.log
