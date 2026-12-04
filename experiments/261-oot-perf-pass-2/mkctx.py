#!/usr/bin/env python3
"""mkctx.py PROMPTS_DIR -- w261: longer timing prompts from w253's ctx-32k.txt (public radiance docs): ctx-64k / ctx-128k = the 32k filler
repeated 2 / 4 times + the same request (~65.4k / ~130.9k tokens; timing only). (ctx-200 / ctx-400, the short TTFT prompts, are w256's files,
copied in `prompts/`.)"""
import os, sys
d = sys.argv[1]; ask = "\n\nSummarize the text above in detail, section by section."
t = open(f"{d}/ctx-32k.txt").read(); assert t.endswith(ask); body = t[: -len(ask)]
for name, n in (("64k", 2), ("128k", 4)):
    open(f"{d}/ctx-{name}.txt", "w").write("\n\n".join([body] * n) + ask)
print({n: os.path.getsize(f"{d}/ctx-{n}.txt") for n in ("32k", "64k", "128k")})
