#!/bin/bash
# build the fuse-off bench variant (bench option only) at low priority beside the e2e, then queue its bench run
cd /data/w256; J=2 nice -n 19 ./bvar.sh fo > logs/bvar-fo.out 2>&1
