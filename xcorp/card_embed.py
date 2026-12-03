#!/usr/bin/env python3
"""card_embed.py OUTDIR RESULTS_DIR... -- 12-02: embed audit cards (title + claim + mechanism + better_option) with harrier-oss-v1-0.6b
on iceman (sts_query prompt: symmetric similarity), save vecs.npy + cards.jsonl, then every card's top-10 neighbours (cosine)."""
import glob, json, os, sys, urllib.request
import numpy as np
API = os.environ.get("EMB_API", "http://192.168.1.7:8001/v1/embeddings"); MODEL = "harrier-oss-v1-0.6b"
out = sys.argv[1]; cards = []
for d in sys.argv[2:]:
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        o = json.load(open(f))
        for i, c in enumerate(o.get("cards", [])):
            t = " | ".join(str(c.get(k, "")).strip() for k in ("title", "claim", "mechanism", "better_option") if c.get(k))
            cards.append({"key": f"{o.get('chunk_id')}#{i}", "model": o.get("model"), "run": os.path.basename(os.path.dirname(d.rstrip('/'))) or d,
                          "title": c.get("title", ""), "claim": c.get("claim", ""), "text": t[:6000]})
def emb(batch):
    body = json.dumps({"model": MODEL, "input": batch, "prompt_name": "sts_query"}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(API, body, {"Content-Type": "application/json"}), timeout=600))
    v = [None] * len(batch)
    for x in r["data"]: v[x["index"]] = x["embedding"]
    return v
V = []
for i in range(0, len(cards), 64): V += emb([c["text"] for c in cards[i:i + 64]])
V = np.asarray(V, np.float32); V /= np.linalg.norm(V, axis=1, keepdims=True)
np.save(os.path.join(out, "vecs.npy"), V)
with open(os.path.join(out, "cards.jsonl"), "w") as f:
    for c in cards: f.write(json.dumps(c, ensure_ascii=False) + "\n")
S = V @ V.T; np.fill_diagonal(S, -1); nn = np.argsort(-S, axis=1)[:, :10]
np.save(os.path.join(out, "nn10.npy"), nn); np.save(os.path.join(out, "nn10_cos.npy"), np.take_along_axis(S, nn, 1))
top = np.take_along_axis(S, nn[:, :1], 1)[:, 0]
print(len(cards), "cards; nearest-neighbour cosine percentiles:", {q: round(float(np.percentile(top, q)), 4) for q in (5, 25, 50, 75, 90, 95, 99)})
print("all-pairs cosine percentiles:", {q: round(float(np.percentile(S[np.triu_indices(len(S), 1)], q)), 4) for q in (50, 90, 99, 99.9)})
