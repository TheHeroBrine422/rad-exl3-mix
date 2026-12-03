#!/bin/bash
cd /data/w256; export PATH=/opt/rocm/bin:$PATH ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
./bench.sh i8s 1 "fin2 i8s" --rate 2 --modes a8 --m 17,24,32,48,64,96,128 --cold --reps 20
flock /root/card0.lock build-i8s/plugins/exl3i/test_ks build-i8s/radiance_home/kernels/exl3i.so --rates 2,4 > logs/i8s-testks.txt 2>&1
