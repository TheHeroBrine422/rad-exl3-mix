cd /data/w256; J=8 ./bvar.sh ks64b > logs/bvar-ks64b.out 2>&1 || exit 1
export PATH=/opt/rocm/bin:$PATH ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
for k in 1 2 4 8; do rm -rf rp/b-ks$k; flock /root/card0.lock rocprofv3 --kernel-trace -d rp/b-ks$k -o out -- build-ks64b/plugins/exl3i/bench_twopass build-ks64b/radiance_home/kernels/exl3i.so --rate 2 --modes a8 --m 64 --shapes down --reps 20 --ksplit $k > rp/b-ks$k.txt 2>&1; python3 rpk.py rp/b-ks$k/out_results.db | head -2; done
