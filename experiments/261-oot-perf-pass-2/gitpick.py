#!/usr/bin/env python3
"""gitpick.py FILE KEYWORD.. -- stage (git apply --cached) the hunks of FILE's working-tree diff whose text contains any KEYWORD; run in
the repo. For splitting one file's edits into separate commits without an interactive add."""
import subprocess, sys
f, keys = sys.argv[1], sys.argv[2:]
d = subprocess.run(["git", "diff", "-U3", "--", f], capture_output=True, text=True).stdout
i = d.index("\n@@ "); head, body = d[: i + 1], d[i + 1:]
hunks = ["@@ " + h for h in body.split("\n@@ ")]; hunks[0] = hunks[0][3:] if hunks[0].startswith("@@ @@") else hunks[0]
sel = [h if h.endswith("\n") else h + "\n" for h in hunks if any(k in h for k in keys)]
print(f"{f}: {len(sel)} of {len(hunks)} hunks")
if sel: subprocess.run(["git", "apply", "--cached", "--recount", "-"], input=head + "".join(sel), text=True, check=True)
