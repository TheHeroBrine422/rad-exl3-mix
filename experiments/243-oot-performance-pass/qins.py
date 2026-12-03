import sys
# qins.py AFTER_PREFIX LINE... : insert LINEs into /data/w256/queue.txt after the first line starting with AFTER_PREFIX
q = "/data/w256/queue.txt"
L = open(q).read().split("\n")
i = [n for n, l in enumerate(L) if l.startswith(sys.argv[1])][0]
L[i + 1:i + 1] = sys.argv[2:]
open(q, "w").write("\n".join(L))
print("inserted after line", i + 1)
