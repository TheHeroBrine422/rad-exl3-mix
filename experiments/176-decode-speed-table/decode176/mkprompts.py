#!/usr/bin/env python3
"""mkprompts.py TOKENIZER_DIR FILLER_DIR OUT_DIR -- #176 (w138) prompt files for bench.py.

ctx-0: a one-line request. ctx-4k / 16k / 32k: public technical text (the stock radiance release's own docs, *.md,
sorted, repeated if short) cut to a token count such that the chat prompt (template + bench.py's nonce line + this
text) is ~4096 / 16384 / 32768 tokens, then a request to summarize it. Not corpus data: timing only.
Writes OUT_DIR/counts.json (token counts of each file's text under the tokenizer)."""
import glob, json, os, sys
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
files = sorted(glob.glob(os.path.join(sys.argv[2], "**", "*.md"), recursive=True))
filler = "\n\n".join(open(f, errors="replace").read() for f in files)
ids = tok(filler, add_special_tokens=False)["input_ids"]
while len(ids) < 40000:
    ids = ids + ids
out = sys.argv[3]
os.makedirs(out, exist_ok=True)
ask = "\n\nSummarize the text above in detail, section by section."
OVERHEAD = 48  # chat template + nonce line + the request, measured on the server's usage.prompt_tokens
counts = {}
open(os.path.join(out, "ctx-0.txt"), "w").write(
    "Write a detailed essay on the history of the printing press, from Gutenberg to modern offset printing.")
counts["0"] = len(tok(open(os.path.join(out, "ctx-0.txt")).read(), add_special_tokens=False)["input_ids"])
for name, n in (("4k", 4096), ("16k", 16384), ("32k", 32768)):
    t = tok.decode(ids[: n - OVERHEAD]) + ask
    open(os.path.join(out, f"ctx-{name}.txt"), "w").write(t)
    counts[name] = len(tok(t, add_special_tokens=False)["input_ids"])
json.dump({"files": [os.path.relpath(f, sys.argv[2]) for f in files], "counts": counts}, open(os.path.join(out, "counts.json"), "w"), indent=1)
print(counts)
