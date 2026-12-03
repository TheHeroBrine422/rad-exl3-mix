import re, sys, collections
L = open(sys.argv[1]).read().splitlines()
i = max(k for k, l in enumerate(L) if 'per-op timing, rank 0' in l)
tot = collections.Counter(); calls = collections.Counter()
for l in L[i+8:]:
    m = re.match(r'\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\w+)\s+\S+\s+\S+\s+(\S+)\s*(.*)', l)
    if not m:
        if 'total' in l: print(l.strip()); break
        continue
    op, rest = m.group(5), m.group(6)
    key = op
    if op == 'exl3i_dense':
        key = 'exl3i_dense head' if 'N=248320' in rest else ('exl3i_dense a8' if 'act=a8' in rest else 'exl3i_dense f16')
    tot[key] += float(m.group(2)); calls[key] += int(m.group(1))
s = sum(tot.values())
for k, v in tot.most_common(25): print(f"{k:40s} {v:10.1f} ms {100*v/s:5.1f}%  {calls[k]:6d} calls")
print(f"{'sum':40s} {s:10.1f} ms")
