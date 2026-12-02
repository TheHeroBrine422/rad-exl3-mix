import json, struct, sys, urllib.request, os, numpy as np
B = "https://huggingface.co/baidu/%s/resolve/main/%s"
_hdr = {}
def rng(repo, f, a, b):
    req = urllib.request.Request(B % (repo, f), headers={"Range": "bytes=%d-%d" % (a, b - 1)})
    return urllib.request.urlopen(req, timeout=120).read()
def header(repo, f):
    k = (repo, f)
    if k not in _hdr:
        n = struct.unpack("<Q", rng(repo, f, 0, 8))[0]
        _hdr[k] = (8 + n, json.loads(rng(repo, f, 8, 8 + n)))
    return _hdr[k]
def meta(repo, name, idxdir):
    m = json.load(open(os.path.join(idxdir, repo + ".index.json")))["weight_map"]
    f = m[name]; off, h = header(repo, f); return f, off, h[name]
def get(repo, name, idxdir, cache):
    p = os.path.join(cache, (repo + "__" + name).replace("/", "_"))
    f, off, t = meta(repo, name, idxdir)
    if not os.path.exists(p):
        a, b = t["data_offsets"]; open(p + ".part", "wb").write(rng(repo, f, off + a, off + b)); os.rename(p + ".part", p)
    return t["dtype"], t["shape"], open(p, "rb").read()
if __name__ == "__main__":
    idx, cache = sys.argv[1], sys.argv[2]
    for repo in sys.argv[3].split(","):
        for name in sys.argv[4:]:
            try:
                f, off, t = meta(repo, name, idx); print(repo, name, t["dtype"], t["shape"])
            except KeyError: print(repo, name, "missing")
