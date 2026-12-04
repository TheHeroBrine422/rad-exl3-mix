#!/usr/bin/env python3
"""mkreport.py [BUILD..] -- w261: pull the finished rows (sum61.py) and rewrite the report's matrix section (between the
`<!-- matrix:begin -->` / `<!-- matrix:end -->` markers of rad-local/workers/out/w261.md) with one compact table per (file, TP): TTFT, prefill
tok/s, decode step ms (DFlash2 off / on), batches; main, head, ratio. Also writes data/w261/matrix.md (the full sum61 tables) and prints the
coverage found (files x TP x contexts)."""
import os, re, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); builds = sys.argv[1:] or ["main", "head"]
full = subprocess.run([sys.executable, f"{H}/sum61.py"] + builds, capture_output=True, text=True).stdout
open(f"{H}/../../data/w261/matrix.md", "w").write(full)
keep = [l for l in full.splitlines() if l.startswith("###") or l.startswith("| metric") or l.startswith("|---") or
        (l.startswith("|") and "tok/step" not in l and not re.search(r"decode b1 ctx \S+ tok/s", l))]
names = {"q2": "Qwen3.8-27B V3 2.00", "q3": "Qwen3.8-27B V3 3.00", "q4": "Qwen3.8-27B V3 4.00", "q5": "Qwen3.8-27B V3 5.00", "q6": "Qwen3.8-27B V3 6.00",
         "g300": "Gemma-4-26B-A4B m300 (MoE, experts ~3.0, trunk K5)", "g475": "Gemma-4-26B-A4B m475 (MoE, experts ~4.74, trunk K6)"}
out, cov = [], []
for l in keep:
    m = re.match(r"### (\w+), TP(\d)", l)
    if m: out.append(f"\n**{names.get(m[1], m[1])}, TP{m[2]}** (`{m[1]}`)\n"); cov.append(f"{m[1]}/TP{m[2]}")
    else: out.append(l)
body = "\n".join(out).strip() + "\n"
rp = "/workspace/rad-local/workers/out/w261.md"; s = open(rp).read()
a, b = "<!-- matrix:begin -->", "<!-- matrix:end -->"
if a in s:
    s = s[: s.index(a) + len(a)] + "\n" + body + s[s.index(b):]
    open(rp, "w").write(s)
print("coverage:", " ".join(cov), "| rows", sum(1 for l in out if l.startswith("| ") and not l.startswith("| metric")))
