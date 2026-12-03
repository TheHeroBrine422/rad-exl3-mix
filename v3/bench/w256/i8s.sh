#!/bin/bash
cd /data/w256; J=3 nice -n 19 ./bvar.sh i8s > logs/bvar-i8s.out 2>&1; tail -n 30 logs/bvar-i8s.out | grep -E "error|BVAR|FAIL" | head -20
