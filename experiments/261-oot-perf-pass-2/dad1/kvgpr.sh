#!/bin/bash
# w261 dad1 kvgpr.sh (w256's) BUILD OBJ_PATTERN [KERNEL_GREP] -- the gfx1201 code object of one exl3i object file of build-BUILD (its .hip_fatbin
# section, unbundled) -> /data/w261/isa/BUILD/NAME.co; prints per kernel (demangled, grep-filtered): VGPRs, SGPRs, spill, LDS.
B=/opt/rocm/llvm/bin; W=/data/w261; N=$1; P=$2; G=${3:-.}
mkdir -p $W/isa/$N; cd $W/isa/$N
O=$(find $W/build-$N/plugins/exl3i/CMakeFiles -name "$P" | head -1); [ -z "$O" ] && { echo "no $P"; exit 1; }
C=$(basename $O .o).co
$B/llvm-objcopy --dump-section .hip_fatbin=$C.fb $O /dev/null && $B/clang-offload-bundler --unbundle --type=o --input=$C.fb \
  --targets=hip-amdgcn-amd-amdhsa--gfx1201 --output=$C && rm -f $C.fb
$B/llvm-readelf --notes $C | python3 -c '
import sys, re, subprocess
txt = sys.stdin.read(); ks = re.split(r"\n  - \.args:", txt)
rows = []
for k in ks[1:]:
    g = lambda f: (re.search(r"\." + f + r":\s+(\S+)", k) or [None, "?"])[1]
    rows.append((g("name"), g("vgpr_count"), g("sgpr_count"), g("vgpr_spill_count"), g("group_segment_fixed_size")))
names = subprocess.run(["'$B'/llvm-cxxfilt"], input="\n".join(r[0] for r in rows), capture_output=True, text=True).stdout.split("\n")
for r, n in zip(rows, names):
    if re.search(sys.argv[1], n): print(f"v{r[1]:>4s} s{r[2]:>4s} spill{r[3]:>3s} lds{r[4]:>6s}  {n[:220]}")
' "$G"
