#!/bin/bash
# isa.sh SRC OUT.s [UNIT] -- device asm of exl3i's UNIT (exl3i_nt_cb1 = mul1i8) from tree SRC with the b10d build's flags
# (ROCm 10.1 VOPD clang, compile_commands.json), --offload-device-only -S; env XF: extra flags (e.g. -DEXL3I_DEC_PF=3).
# OUT.s must be an absolute path (the compile runs in the build dir). (w137, fractional-K decode)
S=$1; O=$2; U=${3:-exl3i_nt_cb1}; B=/data/q27/w137/b10d/pb/exl3i
cmd=$(python3 -I -c "
import json,sys
for e in json.load(open(sys.argv[1])):
    if e['file'].endswith('/'+sys.argv[2]+'.hip'): print(e['command'])
" $B/compile_commands.json $U)
cmd=${cmd//\/data\/q27\/w137\/srcd/$S}
cmd=$(echo "$cmd $XF" | sed -E 's/ -o [^ ]+\.hip\.o / -o '"${O//\//\\/}"' /; s/ -c / -S --offload-device-only /; s/-cuid=[^ ]+//')
cd $B && nice -n 10 bash -c "$cmd"
