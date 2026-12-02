#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""dd252.py -- w252 near-duplicate index: 13-gram overlap on Qwen3.8 token ids.
Every window of 13 consecutive tokens is hashed (64 bit, polynomial + mix); windows whose hash has (h & 3) == 0 (a 1/4 sample, deterministic, the same windows in every document) are kept.
Index = the sorted unique sampled hashes of every document of calib + public + xcorp-v1 + xgap-v1 (the xgap new docs), with the number of DOCUMENTS each occurs in; a window that occurs in
>= BOILER documents (licence headers, templates, tool schemas, chat preambles) is not evidence. scan(tokens) -> (sampled windows, windows found in the index that are not boilerplate).
  build:  python3 -I dd252.py build OUT.npz  (colo; reads /data/xgap/v1/corpus + /data/xcorp/ref/corpus/public.jsonl; 24 worker processes)
  test:   python3 -I dd252.py test INDEX.npz  (self-test: indexed documents are found, a pasted window is found, unrelated documents are not)"""
import glob, json, os, sys, time
import numpy as np

K = 13; BOILER = 6
P = np.uint64(0x9E3779B97F4A7C15)


def windows(t):
    """all K-gram hashes of the token array t -> uint64[n-K+1]"""
    n = len(t)
    if n < K: return np.zeros(0, np.uint64)
    t = np.asarray(t).astype(np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        acc = np.zeros(n - K + 1, np.uint64)
        for k in range(K): acc = acc * P + t[k:n - K + 1 + k]
        acc ^= acc >> np.uint64(29); acc = acc * np.uint64(0xBF58476D1CE4E5B9); acc ^= acc >> np.uint64(32)
    return acc


def sampled(t):
    w = windows(t)
    return w[(w & np.uint64(3)) == 0]


def sampled_pos(t):
    """(sampled window hashes, index of each window's LAST token)"""
    w = windows(t); m = (w & np.uint64(3)) == 0
    return w[m], np.nonzero(m)[0] + K - 1


def corpus_files():
    X = "/data/xgap/v1/corpus"
    fs = [f"{X}/calib/calib.jsonl", "/data/xcorp/ref/corpus/public.jsonl"] + sorted(glob.glob(f"{X}/xcorp-v1/*.jsonl")) + sorted(glob.glob(f"{X}/xgap-v1/*/*.jsonl"))
    return [f for f in fs if "pisess" not in f]


_tk = None
def tk():
    global _tk
    if _tk is None:
        from transformers import AutoTokenizer
        _tk = AutoTokenizer.from_pretrained("/data/models/qwen38-27b-bf16"); _tk.model_max_length = 10 ** 9
    return _tk


def tokens_of(texts):
    return tk()(texts, add_special_tokens=False)["input_ids"]


def one_file(f):
    vs = []; n = 0
    batch = []
    def flush():
        nonlocal n
        if not batch: return
        for ids in tokens_of([b for b in batch]):
            n += 1
            s = sampled(np.asarray(ids, np.int64))
            if len(s): vs.append(np.unique(s))      # per document: each window once
        batch.clear()
    for l in open(f, encoding="utf-8"):
        batch.append(json.loads(l)["prompt"])
        if len(batch) >= 64: flush()
    flush()
    if not vs: return f, n, np.zeros(0, np.uint64), np.zeros(0, np.int64)
    u, c = np.unique(np.concatenate(vs), return_counts=True)
    return f, n, u, c


def build(out):
    from multiprocessing import Pool
    fs = corpus_files(); t0 = time.time(); ndocs = 0; U = []; C = []
    with Pool(int(os.environ.get("DD_PROCS", 24))) as pool:
        for f, n, u, c in pool.imap_unordered(one_file, sorted(fs, key=os.path.getsize, reverse=True)):
            ndocs += n; U.append(u); C.append(c); print(f"{len(U)}/{len(fs)} {os.path.basename(f)} docs {n} windows {len(u)} ({time.time() - t0:.0f}s)", flush=True)
    u = np.concatenate(U); c = np.concatenate(C)
    uu, inv = np.unique(u, return_inverse=True)
    cc = np.bincount(inv, weights=c).astype(np.int64)
    np.savez(out + ".part.npz", vals=uu, cnt=np.minimum(cc, 65535).astype(np.uint16), ndocs=ndocs, files=np.array(fs))
    os.replace(out + ".part.npz", out)
    print(f"index: {ndocs} docs, {len(uu)} sampled windows, {int((cc >= BOILER).sum())} boilerplate (>= {BOILER} docs); {time.time() - t0:.0f}s")


class Index:
    def __init__(self, path):
        z = np.load(path); self.vals = z["vals"]; self.cnt = z["cnt"]; self.ndocs = int(z["ndocs"])

    def scan(self, ids, gen=None):
        """-> (n sampled windows, n found in the index and not boilerplate); gen = a 0/1 mask per token: only windows whose last token is a model-written token count (chats: the tool schemas /
        system text of the prompt are shared across data sets legitimately, the scored text is what must be new)"""
        if gen is None: s = sampled(np.asarray(ids, np.int64))
        else:
            s, e = sampled_pos(np.asarray(ids, np.int64)); s = s[np.asarray(gen)[e] == 1]
        if not len(s): return 0, 0
        i = np.searchsorted(self.vals, s); i[i >= len(self.vals)] = 0
        hit = (self.vals[i] == s) & (self.cnt[i] < BOILER)
        return len(s), int(hit.sum())


def test(path):
    ix = Index(path); rng = np.random.default_rng(0)
    for f in ("/data/xgap/v1/corpus/calib/calib.jsonl", "/data/xgap/v1/corpus/xgap-v1/long-docs/gutenberg.jsonl"):
        if not os.path.exists(f): continue
        ls = open(f).read().split("\n")[:-1]; pick = [json.loads(ls[i]) for i in rng.choice(len(ls), 25, replace=False)]
        fr = []
        for d in pick:
            ids = tokens_of([d["prompt"]])[0]; n, h = ix.scan(ids); fr.append(h / max(n, 1))
        print(f"indexed docs of {os.path.basename(f)}: hit fraction min {min(fr):.2f} median {np.median(fr):.2f}")
    # a 300-token window of an indexed document pasted into 1500 tokens of other text is found (about 75 sampled windows)
    d = json.loads(open("/data/xgap/v1/corpus/calib/calib.jsonl").readline()); a = tokens_of([d["prompt"]])[0]
    cf = sorted(glob.glob("/data/xgap/w252/cand/uspto.jsonl") + glob.glob("/data/xgap/w252/cand/loc.jsonl"))[0]      # a candidate document (not indexed)
    other = tokens_of([json.loads(open(cf).readline())["prompt"]])[0]
    mix = other[:600] + a[200:500] + other[1500:2100]; n, h = ix.scan(mix); print(f"300-token paste in 1500 tokens: sampled {n} hits {h} (expected about 70 of ~370)")
    r = rng.integers(0, 150000, 3000); n, h = ix.scan(r); print(f"random token ids: sampled {n} hits {h}")


if __name__ == "__main__":
    if sys.argv[1] == "build": build(sys.argv[2])
    elif sys.argv[1] == "test": test(sys.argv[2])
