#!/usr/bin/env python3
"""kloop.py ASM.s PATTERN... -- for each kernel whose mangled name matches every PATTERN (substring), its instruction
counts: total, and in each loop body (a back edge `s_cbranch_* .LBBx_y` / `s_branch` to an earlier label: the lines
between label and branch), by class (VALU v_*, SALU s_*, VMEM buffer_/global_, LDS ds_, waits s_wait*), plus the
VALU opcode histogram of the largest loop. (w137, fractional-K decode)"""
import re, sys
from collections import Counter
lines = open(sys.argv[1]).read().splitlines()
pats = sys.argv[2:]
starts = [(i, l.split(':')[0]) for i, l in enumerate(lines) if re.match(r'^_Z\S+:', l)]
def cls(op):
    if op.startswith('v_'): return 'valu'
    if op.startswith(('buffer_', 'global_')): return 'vmem'
    if op.startswith('ds_'): return 'lds'
    if op.startswith('s_wait') or op.startswith('s_delay'): return 'wait'
    if op.startswith('s_'): return 'salu'
    return 'other'
for si, (i0, name) in enumerate(starts):
    if not all(p in name for p in pats): continue
    i1 = starts[si + 1][0] if si + 1 < len(starts) else len(lines)
    body = lines[i0:i1]
    end = next((k for k, l in enumerate(body) if l.startswith('.Lfunc_end')), len(body))
    body = body[:end + 1]
    ins = [(k, l.split()[0]) for k, l in enumerate(body) if l.startswith('\t') and not l.strip().startswith(('.', ';')) and l.split()]
    labels = {l.split(':')[0]: k for k, l in enumerate(body) if re.match(r'^\.LBB\d+_\d+:', l)}
    loops = []
    for k, l in enumerate(body):
        m = re.match(r'\s+s_(?:cbranch_\w+|branch)\s+(\.LBB\d+_\d+)', l)
        if m and m.group(1) in labels and labels[m.group(1)] < k:
            loops.append((labels[m.group(1)], k))
    print(f"{name[:110]}\n  total {len(ins)}: {dict(Counter(cls(o) for _, o in ins))}")
    best = None
    for a, b in loops:
        li = [o for k, o in ins if a <= k <= b]
        c = Counter(cls(o) for o in li)
        print(f"  loop lines {a}-{b}: {len(li)} ins {dict(c)}")
        if best is None or len(li) > best[0]: best = (len(li), li)
    if best:
        h = Counter(o for o in best[1] if o.startswith('v_'))
        print("  largest loop VALU:", ", ".join(f"{o} {n}" for o, n in h.most_common(28)))
