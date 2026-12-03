#!/bin/bash
# w253: oot plugins (keptn42/radiance-exl3-oot, commit in the report) via the repo's install.sh against the stock 2.4.1 SDK prefix (build-stock.sh).
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w253; cd $W/src-oot || exit 1
nice -n 5 ./install.sh --prefix $W/sdk --home $W/oot-home --gpu-targets gfx1201 --jobs ${J:-6} --build-dir $W/build-oot > $W/logs/build-oot.log 2>&1
echo INSTALL_SH_RC=$?
