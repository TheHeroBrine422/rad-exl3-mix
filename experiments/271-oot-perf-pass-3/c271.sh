#!/bin/bash
# w271c c271.sh -- box2 chain (restartable: each step skips on its output): waits for the stock 2.5.0 SDK (build-stock250.sh), then
# full installs of src-r (the rebased -2 head) and src-k (+ kernel options) -> home-r / home-k (build-main.sh), then on card 3
# verify.sh r and k, while card 2 reads the KL list list-c271-c2.txt (runlist.sh) once both homes exist. Log logs/c271.out.
# Stop: touch /data/q27/w271/STOP-c271 (between steps) and STOP-list-c271-c2.txt (the KL list).
W=/data/q27/w271; cd $W
until [ -x sdk250/bin/radiance ] && grep -q INSTALL_RC=0 logs/stock250.out 2>/dev/null; do
  [ -e STOP-c271 ] && exit 0; grep -q 'BUILD_RC=[1-9]\|INSTALL_RC=[1-9]' logs/stock250.out 2>/dev/null && { echo "SDK FAIL"; exit 1; }; sleep 30
done
echo "sdk250 ready $(date +%T)"
for n in r k; do
  [ -e STOP-c271 ] && exit 0
  if [ ! -s home-$n/kernels/ktqi.so ]; then J=24 bash build-main.sh $n; echo "build-main $n: $(tail -n 1 logs/build-$n.log) $(date +%T)"; fi
done
if [ -s home-r/kernels/ktqi.so ] && [ -s home-k/kernels/ktqi.so ]; then
  setsid nohup bash runlist.sh list-c271-c2.txt > logs/run-c271-c2.out 2>&1 < /dev/null &
fi
for n in r k; do
  [ -e STOP-c271 ] && exit 0
  grep -q VERIFY_DONE logs/verify-$n.sum 2>/dev/null || { CARD=3 J=24 bash verify.sh $n; echo "verify $n done $(date +%T)"; }
done
echo C271_DONE
