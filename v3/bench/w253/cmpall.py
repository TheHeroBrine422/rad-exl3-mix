#!/usr/bin/env python3
"""cmpall.py -- pull the finished dad1 score rows (ours-X / oot-X pairs, plus the -b repeats) and print / append cmp.py's verdict per pair to data/w253/equiv.jsonl."""
import json, os, subprocess, sys
D = "/workspace/rad-exl3-mix/data/w253"; G = f"{D}/golden-jc228s4"; S = f"{D}/scores"
SSH = "/workspace/rad-local/bin/ssh-dad1.sh"
names = subprocess.run([SSH, "ls /data/w253/scores/*.json"], capture_output=True, text=True).stdout.split()
have = sorted(os.path.basename(n)[:-5] for n in names)
for n in have:
    for ext in (".json", ".json.rows"):
        if not os.path.exists(f"{S}/{n}{ext}"):
            open(f"{S}/{n}{ext}", "wb").write(subprocess.run([SSH, f"cat /data/w253/scores/{n}{ext}"], capture_output=True).stdout)
def pair(a, b, label):
    if a in have and b in have:
        r = json.loads(subprocess.run([sys.executable, f"{os.path.dirname(os.path.abspath(__file__))}/cmp.py", G, f"{S}/{a}.json.rows", f"{S}/{b}.json.rows", "--label", label], capture_output=True, text=True).stdout)
        s = r["scored"]
        print(f"{label:34s} KLD ours {s['kld_a']:.6f} oot {s['kld_b']:.6f}  d {s['diff']:+.2e} ({s['rel_pct']:+.4f} %)  ratio CI [{s['ratio_ci95'][0]:.6f},{s['ratio_ci95'][1]:.6f}]  "
              f"max|dKLD| {s['max_row_dkld']:.2e}  identical rows {100*s['rows_identical_frac']:.3f} %  top1 {s['top1_a']:.5f}/{s['top1_b']:.5f} flag-diff {s['top1_flag_differs_frac']:.2e}  {s['class']}")
        return r
out = []
for f in ("v3-2.00-he", "v3-2.00-vr", "v31-2.00-he", "v31-2.00-vr", "v3-3.00-he", "v3-3.00-vr", "v31-3.00-he", "v31-3.00-vr"):
    a = f"ours-{f}-a" if f"ours-{f}-a" in have else f"ours-{f}"
    r = pair(a, f"oot-{f}", f"ours vs oot  {f}")
    if r: out.append(r)
for lab, a, b in (("ours run a vs b (v3-2.00-he)", "ours-v3-2.00-he-a", "ours-v3-2.00-he-b"), ("oot run a vs b (v3-2.00-he)", "oot-v3-2.00-he", "oot-v3-2.00-he-b")):
    r = pair(a, b, lab)
    if r: out.append(r)
for lab, a, b in (("ours vs ours-rebuilt-on-dad1 (v3-2.00-he)", "ours-v3-2.00-he-a", "ours-rb-v3-2.00-he"),
                  ("ours vs oot-wpe (GEMV waves_per_eu removed) (v3-2.00-he)", "ours-v3-2.00-he-a", "oot-wpe-v3-2.00-he"),
                  ("ours vs oot-pf5 (a8 gemmd waves_per_eu 6) (v3-2.00-he)", "ours-v3-2.00-he-a", "oot-pf5-v3-2.00-he"),
                  ("ours vs oot-fix (both reverted) (v3-2.00-he)", "ours-v3-2.00-he-a", "oot-fix-v3-2.00-he"),
                  ("ours vs oot-fix (both reverted) (v3-3.00-he)", "ours-v3-3.00-he", "oot-fix-v3-3.00-he"),
                  ("ours vs oot-fix2 (three reverted) (v3-2.00-he)", "ours-v3-2.00-he-a", "oot-fix2-v3-2.00-he")):
    r = pair(a, b, lab)
    if r: out.append(r)
open(f"{D}/equiv.jsonl", "w").write("\n".join(json.dumps(r) for r in out) + "\n")
