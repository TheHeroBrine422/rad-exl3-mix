#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""tables252.py MANIFEST_DIR > tables.md -- w252: per set, per category and per source repo: documents / tokens / scored rows, the licence strings, dedup overlap numbers (from the no-text manifests jn<set>.manifest.jsonl)."""
import collections, json, re, sys
import numpy as np
D = sys.argv[1]; SETS = [("calib", "JN-calib"), ("gap", "JN-gap"), ("ood", "JN-ood")]


def repo(m):
    s = m["source"]; p = s.split("/")
    return "/".join(p[:2]) if len(p) >= 2 else s


for t, name in SETS:
    ms = [json.loads(l) for l in open(f"{D}/jn{t}.manifest.jsonl")]
    print(f"\n## {name}: {len(ms)} documents, {sum(m['tokens'] for m in ms):,} tokens, {sum(m['gen_rows'] for m in ms):,} scored rows (max doc {max(m['tokens'] for m in ms):,} tokens)\n")
    print("| category | docs | tokens | scored rows | median doc tokens |\n|---|---|---|---|---|")
    cs = collections.defaultdict(list)
    for m in ms: cs[m["cell"]].append(m)
    for c, v in sorted(cs.items(), key=lambda kv: -sum(m["gen_rows"] for m in kv[1])):
        print(f"| {c} | {len(v)} | {sum(m['tokens'] for m in v):,} | {sum(m['gen_rows'] for m in v):,} | {int(np.median([m['tokens'] for m in v])):,} |")
    print("\n| source (HF repo) | docs | tokens | licence(s) in the records |\n|---|---|---|---|")
    ss = collections.defaultdict(list)
    for m in ms: ss[repo(m)].append(m)
    for r, v in sorted(ss.items(), key=lambda kv: -len(kv[1])):
        lic = collections.Counter(re.sub(r"https?://\S+", "", m.get("lic") or "?").strip(" -") for m in v)
        print(f"| {r} | {len(v)} | {sum(m['tokens'] for m in v):,} | {'; '.join(f'{k} ({n})' for k, n in lic.most_common(4))} |")
    ef = np.array([m["dd"]["ext_frac"] for m in ms]); ifr = np.array([m["dd"]["int_frac"] for m in ms])
    print(f"\ndedup (13-gram windows, sampled 1/4; text: every window, chat: windows ending in scored tokens): external overlap with calib + public + xcorp + xgap: max {ef.max():.3f}, 99th pct {np.percentile(ef, 99):.3f}, mean {ef.mean():.4f}, "
          f"{int((ef > 0).sum())} docs with any non-boilerplate hit, {int((ef >= 0.05).sum())} with >= 5 %; internal (vs documents accepted earlier in the three sets): max {ifr.max():.3f}.")
