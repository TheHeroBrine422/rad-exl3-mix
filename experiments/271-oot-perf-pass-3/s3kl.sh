#!/bin/bash
# w271 s3kl.sh -- box2, unattended, restartable: builds the step-3 tree on the rebased base (src-s3r: exl3i.so + qwen35 / gemma4 arch plugins,
# base home-h2) as s3r and two rule variants from the same source -- s3a (-DEXL3I_I8V_ROWS_K5=65 -DEXL3I_I8V_ROWS_K6=65: at 64 rows only the
# rates up to K4 take int8 rows = what the per-rate rule does to a launch of 17 .. 32 rows) and s3b (K5 17, K6 65: = a launch of 33 .. 48 rows;
# radiance refuses max-num-batched-tokens < 64 on this model, so the rule's smaller launches are read at 64 rows this way) --, runs s3r's
# test_ks on card 2, then the jc228 KL reads of list-s3r-c2.txt. Logs logs/bvar-s3{r,a,b}.out, logs/test_ks-s3r.log, logs/run-s3r-c2.out.
cd /data/q27/w271
[ -e home-s3r/kernels/exl3i.so ] || BASEHOME=home-h2 J=14 ./bvar.sh s3r q > logs/bvar-s3r.out 2>&1 &
[ -e home-s3a/kernels/exl3i.so ] || BASEHOME=home-h2 J=14 ./bvar.sh s3a q "-DEXL3I_I8V_ROWS_K5=65 -DEXL3I_I8V_ROWS_K6=65" > logs/bvar-s3a.out 2>&1 &
[ -e home-s3b/kernels/exl3i.so ] || BASEHOME=home-h2 J=14 ./bvar.sh s3b q "-DEXL3I_I8V_ROWS_K5=17 -DEXL3I_I8V_ROWS_K6=65" > logs/bvar-s3b.out 2>&1 &
wait
if [ ! -s logs/test_ks-s3r.log ]; then
  ( export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=2 LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
    flock /data/q27/locks/card2.lock build-s3r/plugins/exl3i/test_ks build-s3r/radiance_home/kernels/exl3i.so > logs/test_ks-s3r.log.part 2>&1
    echo "rc=$?" >> logs/test_ks-s3r.log.part; mv logs/test_ks-s3r.log.part logs/test_ks-s3r.log )
fi
./runlist.sh list-s3r-c2.txt > logs/run-s3r-c2.out 2>&1
echo S3KL_DONE
