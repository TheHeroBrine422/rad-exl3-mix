#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""classify186.py TOKENIZER GOLDEN[:PART] ... -- per-document script / language stats for #186's diagnostic golden.

Decodes each document's tokens from the golden's tokens.i32 (text stays on the machine that holds the golden) and
prints one JSON line per document with: golden, part, idx (the golden's own doc index), orig (the calib / xcorp index
the golden records), source, category, tokens, letters, nonlatin (share of letters whose Unicode script is not
LATIN), latin (share of letters in LATIN script), scripts (top 3 letter scripts). Only numbers and source names leave
the script; no document text is printed. Run on ds8 with the search venv (python -I)."""
import collections, hashlib, json, sys, unicodedata

import numpy as np
from transformers import AutoTokenizer

tk = AutoTokenizer.from_pretrained(sys.argv[1])
for spec in sys.argv[2:]:
    gd, _, part = spec.partition(":")
    m = json.load(open(f"{gd}/kld.json"))
    tok = np.memmap(f"{gd}/tokens.i32", np.int32, "r")
    off = np.concatenate([[0], np.cumsum([d["tokens"] for d in m["docs"]])])
    for j, d in enumerate(m["docs"]):
        t = np.asarray(tok[off[j]:off[j] + d["tokens"]])
        text = tk.decode(t, skip_special_tokens=False)
        sc = collections.Counter()
        for ch in text:
            if ch.isalpha():
                nm = unicodedata.name(ch, "UNKNOWN")
                sc[nm.split()[0] if nm != "UNKNOWN" else "UNKNOWN"] += 1
        n = sum(sc.values()) or 1
        non = [(c, k) for k, c in sc.items() if k != "LATIN"]
        script = max(non)[1] if non else "LATIN"
        out = {"hash": hashlib.sha1(t.tobytes()).hexdigest()[:16], "script": script, "golden": gd.rstrip("/").split("/")[-1], "part": d.get("part") or part, "idx": j, "orig": d.get("orig"),
               "source": d.get("source"), "category": d.get("category", ""), "tokens": d["tokens"],
               "letters": sum(sc.values()), "nonlatin": round(1 - sc["LATIN"] / n, 4), "latin": round(sc["LATIN"] / n, 4),
               "scripts": dict(sc.most_common(3))}
        print(json.dumps(out, ensure_ascii=False), flush=True)
