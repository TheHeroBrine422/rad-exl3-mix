#!/usr/bin/env python3
"""mkprompts53.py TOKENIZER_JSON FILLER_DIR OUT_DIR -- prompt files for bench53.py (timing only; filler = public *.md docs, as decode176/mkprompts.py).
ctx-0: a one-line request; ctx-2k / 8k / 32k: filler cut so the chat prompt is ~2048 / 8192 / 32768 tokens, then a request to summarize it."""
import glob, json, os, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
files = sorted(glob.glob(os.path.join(sys.argv[2], "**", "*.md"), recursive=True))
ids = tok.encode("\n\n".join(open(f, errors="replace").read() for f in files), add_special_tokens=False).ids
while len(ids) < 40000: ids = ids + ids
out = sys.argv[3]; os.makedirs(out, exist_ok=True)
open(f"{out}/ctx-0.txt", "w").write("Write a detailed essay on the history of the printing press, from Gutenberg to modern offset printing.")
ask = "\n\nSummarize the text above in detail, section by section."
counts = {}
for name, n in (("2k", 2048), ("8k", 8192), ("16k", 16384), ("32k", 32768)):
    t = tok.decode(ids[: n - 48]) + ask
    open(f"{out}/ctx-{name}.txt", "w").write(t); counts[name] = len(tok.encode(t, add_special_tokens=False).ids)
json.dump({"files": len(files), "counts": counts}, open(f"{out}/counts.json", "w")); print(counts)
