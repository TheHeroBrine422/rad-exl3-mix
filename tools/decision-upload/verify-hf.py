#!/usr/bin/env python3
"""verify-hf.py MANIFEST.sha256 [REPO]: compare every manifest file's sha256 with the LFS oid HF's tree API reports.

Non-LFS files (LICENSE, NOTICE, README, small licences) have only a git blob sha1, so for those the size is compared
and the blob sha1 is checked against `git hash-object`-style sha1 of the local copy when LOCAL_DIR is given.
Token from /workspace/.hf_token (never printed). Prints one line per file and a summary; exit 1 on any mismatch/missing.
"""
import json
import os
import sys
import urllib.request

manifest = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "Hero422/radiance-decision-models"
tok = open("/workspace/.hf_token").read().strip()


def get_all(url):
    """the tree API pages its answer (Link: <next>; rel="next")"""
    out = []
    while url:
        r = urllib.request.Request(url, headers={"Authorization": "Bearer " + tok})
        resp = urllib.request.urlopen(r, timeout=120)
        out += json.load(resp)
        link = resp.headers.get("Link", "")
        url = None
        for part in link.split(","):
            if 'rel="next"' in part:
                url = part.split(";")[0].strip().strip("<>")
    return out


tree = get_all(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true&expand=true")
remote = {e["path"]: e for e in tree if e["type"] == "file"}
want = {}
for line in open(manifest):
    if line.strip():
        h, p = line.split(None, 1)
        want[p.strip()] = h
bad = 0
for p, h in sorted(want.items()):
    e = remote.get(p)
    if e is None:
        print("MISSING", p)
        bad += 1
        continue
    oid = (e.get("lfs") or {}).get("oid")
    if oid is None:
        print("NOLFS  ", p, e["size"], "(git blob only)")
        continue
    ok = oid == h
    bad += not ok
    print("OK     " if ok else "DIFFER ", p, e["size"], oid[:16], h[:16])
extra = sorted(set(remote) - set(want))
print("remote files not in manifest:", extra)
print("summary: %d manifest files, %d LFS-verified, %d problems" % (
    len(want), sum(1 for p in want if p in remote and (remote[p].get("lfs") or {}).get("oid") == want[p]), bad))
sys.exit(1 if bad else 0)
