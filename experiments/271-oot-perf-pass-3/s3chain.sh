#!/bin/bash
# w271 s3chain.sh -- the unattended step-3 chain on box2 (restartable: every step skips its finished outputs). Builds src-s3 (the per-rate INT8
# VERIFY start row: exl3i.so + the qwen35 / gemma4 arch plugins, base home-h2) as home-s3, runs its test_ks on card 2 (a failed test_ks renames
# home-s3 away, so the s3 rows below skip), then on card 3 the e2e DFlash2 rows (list-s3e-c3.txt) and the 6.00 KL reads (list-s3k-c3.txt),
# on card 2 the 5.00 KL reads (list-s3k-c2.txt). Logs: logs/bvar-s3.out, logs/test_ks-s3.log, logs/run-s3{e,k}-c{2,3}.out.
cd /data/q27/w271
if [ ! -e home-s3/kernels/exl3i.so ] && [ ! -e home-s3-FAILED-test_ks ]; then BASEHOME=home-h2 J=20 ./bvar.sh s3 q > logs/bvar-s3.out 2>&1; fi
if grep -q BVAR_OK logs/bvar-s3.out && [ ! -s logs/test_ks-s3.log ]; then
  ( export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=2 LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
    flock /data/q27/locks/card2.lock build-s3/plugins/exl3i/test_ks build-s3/radiance_home/kernels/exl3i.so > logs/test_ks-s3.log.part 2>&1
    echo "rc=$?" >> logs/test_ks-s3.log.part; mv logs/test_ks-s3.log.part logs/test_ks-s3.log )
  grep -q "TEST_KS PASS" logs/test_ks-s3.log || mv home-s3 home-s3-FAILED-test_ks
fi
( ./runspeed.sh list-s3e-c3.txt > logs/run-s3e-c3.out 2>&1; ./runlist.sh list-s3k-c3.txt > logs/run-s3k-c3.out 2>&1 ) &
./runlist.sh list-s3k-c2.txt > logs/run-s3k-c2.out 2>&1
wait
echo S3CHAIN_DONE
