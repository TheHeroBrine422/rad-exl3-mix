#!/bin/bash
# w271 spill.sh BUILD [FILE.hip ..] -- box2: the compiler's resource usage of the kernels in plugins/exl3i/FILE (default exl3i_a8_prep.hip
# exl3i_a8_gemm.hip): recompiles each with build-BUILD's own command line + -Rpass-analysis=kernel-resource-usage into /tmp and prints, per
# kernel name pattern, the count of instances and the range of VGPRs / spilled VGPRs / scratch bytes / occupancy -> logs/spill-BUILD.txt (raw remarks).
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin
W=/data/q27/w271; B=$1; shift; FILES=${@:-exl3i_a8_prep.hip exl3i_a8_gemm.hip}; cd $W/build-$B || exit 1; : > $W/logs/spill-$B.txt
for f in $FILES; do
  c=$(ninja -t commands exl3i 2>/dev/null | grep -E "/plugins/exl3i/$f( |$)" | grep -- " -c " | head -1 | sed 's/ -o [^ ]*/ -o \/tmp\/spill-w271.o/; s/ -MD -MT [^ ]* -MF [^ ]*//')
  [ -z "$c" ] && { echo "no command for $f"; continue; }
  eval "$c -Rpass-analysis=kernel-resource-usage" >> $W/logs/spill-$B.txt 2>&1
done
python3 - $W/logs/spill-$B.txt <<'PY'
import re, sys, collections
cur = None; d = collections.defaultdict(dict)
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"Function Name: (\S+)", l)
    if m: cur = m[1]; continue
    m = re.search(r"\s(TotalSGPRs|VGPRs|ScratchSize \[bytes/lane\]|Occupancy \[waves/SIMD\]|SGPRs Spill|VGPRs Spill|LDS Size \[bytes/block\]): (\d+)", l)
    if m and cur: d[cur][m[1]] = int(m[2])
g = collections.defaultdict(list)
for k, v in d.items():
    name = re.match(r"_Z\d+([A-Za-z_0-9]*?kernel)", k)
    g[name[1] if name else k[:40]].append(v)
for n, vs in sorted(g.items()):
    r = lambda key: (lambda x: f"{min(x)}..{max(x)}" if x and min(x) != max(x) else (str(x[0]) if x else "?"))([v[key] for v in vs if key in v])
    print(f"{n}: {len(vs)} instances | VGPRs {r('VGPRs')} | VGPR spills {r('VGPRs Spill')} | SGPR spills {r('SGPRs Spill')} | scratch B/lane {r('ScratchSize [bytes/lane]')} | occupancy {r('Occupancy [waves/SIMD]')} | LDS {r('LDS Size [bytes/block]')}")
PY
