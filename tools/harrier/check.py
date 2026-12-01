#!/usr/bin/env python3
"""Check a radiance server's /v1/embeddings against the sentence-transformers reference (w248).

    check.py URL REF_DIR texts.json [--out result.json] [--batch 7] [--dims 256] [--only id,...]

Gates: token ids identical (/tokenize with the prompt in front, add_special_tokens as the
embeddings endpoint encodes), per-text cosine >= 0.999, retrieval top-1 agreement (queries rq*
against docs rd*), and `dimensions` (the first N of the reference, renormalised). Texts whose
reference row is NaN (not computed, e.g. the 27B subset) are skipped. Embeddings go in mixed-length
batches per prompt_name (shuffled, fixed seed), and again one text a request.
"""
import argparse
import json
import random
import urllib.error
import urllib.request

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("ref")
ap.add_argument("texts")
ap.add_argument("--out", default="")
ap.add_argument("--batch", type=int, default=7)
ap.add_argument("--dims", type=int, default=256)
ap.add_argument("--only", default="", help="comma-separated ids: check just these")
ap.add_argument("--model", default="", help="the served model name (needed with several models)")
a = ap.parse_args()


def post(path, body):
    req = urllib.request.Request(a.url + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{path}: HTTP {e.code}: {e.read()[:500]!r}")


texts = json.load(open(a.texts, encoding="utf-8"))
ref = np.load(f"{a.ref}/vecs.npy")
ref_ids = json.load(open(f"{a.ref}/ids.json"))
meta = json.load(open(f"{a.ref}/meta.json"))
prompts = meta["prompts"]
use = [i for i, t in enumerate(texts) if not np.isnan(ref[i]).any()]
if a.only:
    keep = set(a.only.split(","))
    use = [i for i in use if texts[i]["id"] in keep]

# token ids
tok_bad = []
for i in use:
    t = texts[i]
    full = (prompts[t["prompt_name"]] if t["prompt_name"] else "") + t["text"]
    got = post("/tokenize", {"prompt": full, "add_special_tokens": True})["tokens"]
    if got != ref_ids[t["id"]]:
        tok_bad.append(t["id"])


def embed(idx, prompt_name, dims=None):
    body = {"input": [texts[i]["text"] for i in idx]}
    if a.model:
        body["model"] = a.model
    if prompt_name:
        body["prompt_name"] = prompt_name
    if dims:
        body["dimensions"] = dims
    r = post("/v1/embeddings", body)
    out = [None] * len(idx)
    for d in r["data"]:
        out[d["index"]] = np.asarray(d["embedding"], dtype=np.float64)
    return out, r.get("usage", {})


rng = random.Random(248)
batched = {}
groups = {}
for i in use:
    groups.setdefault(texts[i]["prompt_name"], []).append(i)
usage_bad = []
for pn, idx in groups.items():
    idx = idx[:]
    rng.shuffle(idx)
    for s in range(0, len(idx), a.batch):
        chunk = idx[s:s + a.batch]
        vs, usage = embed(chunk, pn)
        want = sum(len(ref_ids[texts[i]["id"]]) for i in chunk)
        if usage.get("prompt_tokens", want) != want:
            usage_bad.append((pn, [texts[i]["id"] for i in chunk], usage.get("prompt_tokens"), want))
        for i, v in zip(chunk, vs):
            batched[i] = v
single = {}
for i in use:
    single[i] = embed([i], texts[i]["prompt_name"])[0][0]


def cos(u, v):
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))


rows = []
for i in use:
    r = ref[i].astype(np.float64)
    rows.append({"id": texts[i]["id"], "n_tok": len(ref_ids[texts[i]["id"]]),
                 "cos_batch": cos(batched[i], r), "cos_single": cos(single[i], r),
                 "cos_batch_vs_single": cos(batched[i], single[i]),
                 "norm": float(np.linalg.norm(batched[i]))})
cb = np.array([x["cos_batch"] for x in rows])
if not use:
    raise SystemExit("no texts to check")
cs = np.array([x["cos_single"] for x in rows])

# retrieval
qi = [i for i in use if texts[i]["role"] == "query"]
di = [i for i in use if texts[i]["role"] == "doc"]
ret = {}
if qi and di:
    R = np.stack([ref[i] for i in qi]) @ np.stack([ref[i] for i in di]).T
    G = np.stack([batched[i] for i in qi]) @ np.stack([batched[i] for i in di]).T
    ret = {"n_query": len(qi), "n_doc": len(di),
           "ref_top1": R.argmax(1).tolist(), "rad_top1": G.argmax(1).tolist(),
           "agree": int((R.argmax(1) == G.argmax(1)).sum()),
           "ref_correct": int((R.argmax(1) == np.arange(len(qi))).sum()),
           "max_abs_score_diff": float(np.abs(R - G).max())}

# dimensions
dims = {}
if a.dims:
    pick = use[:6]
    pn = texts[pick[0]]["prompt_name"]
    pick = [i for i in pick if texts[i]["prompt_name"] == pn]
    vs, _ = embed(pick, pn, a.dims)
    cs_d = []
    for i, v in zip(pick, vs):
        r = ref[i][:a.dims].astype(np.float64)
        cs_d.append(cos(v, r))
    dims = {"dims": a.dims, "n": len(pick), "len_ok": all(len(v) == a.dims for v in vs),
            "norm_max_dev": float(max(abs(np.linalg.norm(v) - 1) for v in vs)),
            "cos_min": float(min(cs_d))}

res = {"url": a.url, "ref": a.ref, "ref_meta": meta, "n_texts": len(use),
       "tok_identical": len(use) - len(tok_bad), "tok_mismatch": tok_bad, "usage_mismatch": usage_bad,
       "cos_batch_min": float(cb.min()), "cos_batch_mean": float(cb.mean()),
       "cos_single_min": float(cs.min()), "cos_single_mean": float(cs.mean()),
       "n_below_0999": int((np.minimum(cb, cs) < 0.999).sum()),
       "retrieval": ret, "dimensions": dims, "rows": rows}
summary = {k: v for k, v in res.items() if k not in ("rows", "ref_meta")}
print(json.dumps(summary, indent=1))
worst = sorted(rows, key=lambda x: min(x["cos_batch"], x["cos_single"]))[:5]
print("worst:", json.dumps(worst))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
