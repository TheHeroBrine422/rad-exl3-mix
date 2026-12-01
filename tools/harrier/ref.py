#!/usr/bin/env python3
"""The sentence-transformers reference for harrier-oss-v1 (w248): fp32 on CPU, one text a call
(no padding), each text under its `prompt_name` as SentenceTransformer.encode applies it.

    ref.py MODEL_DIR texts.json OUT_DIR [--dtype fp32|bf16] [--only id,id,...] [--threads N]

Writes OUT_DIR/vecs.npy (normalised, rows in texts.json order, NaN rows for skipped texts),
OUT_DIR/ids.json ({id: token ids}) and OUT_DIR/meta.json (versions, dtype, max_seq_length).
Resumable: a finished OUT_DIR/rows/<id>.npy is not recomputed, and is kept in vecs.npy when a
later run's --only leaves it out.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import transformers
import sentence_transformers
from sentence_transformers import SentenceTransformer

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("texts")
ap.add_argument("out")
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--only", default="")
ap.add_argument("--threads", type=int, default=0)
a = ap.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)

texts = json.load(open(a.texts, encoding="utf-8"))
only = set(filter(None, a.only.split(",")))
os.makedirs(f"{a.out}/rows", exist_ok=True)
dt = torch.float32 if a.dtype == "fp32" else torch.bfloat16
m = SentenceTransformer(a.model, device="cpu", model_kwargs={"torch_dtype": dt})
meta = {"transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__,
        "torch": torch.__version__, "dtype": a.dtype, "max_seq_length": m.max_seq_length,
        "prompts": m.prompts, "default_prompt_name": m.default_prompt_name, "model": a.model}
json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
print(meta, flush=True)

ids = {}
dim = m.get_sentence_embedding_dimension()
vecs = np.full((len(texts), dim), np.nan, dtype=np.float32)
for i, t in enumerate(texts):
    full = (m.prompts[t["prompt_name"]] if t["prompt_name"] else "") + t["text"]
    ids[t["id"]] = m.tokenize([full])["input_ids"][0].tolist()
    row = f"{a.out}/rows/{t['id']}.npy"
    if only and t["id"] not in only:
        if os.path.exists(row):   # computed by an earlier run
            vecs[i] = np.load(row)
        continue
    if not os.path.exists(row):
        t0 = time.time()
        with torch.inference_mode():
            v = m.encode([t["text"]], prompt_name=t["prompt_name"], convert_to_numpy=True,
                         normalize_embeddings=False, batch_size=1)[0].astype(np.float32)
        np.save(row + ".part.npy", v)
        os.replace(row + ".part.npy", row)
        print(f"{t['id']}: {len(ids[t['id']])} tok, {time.time() - t0:.1f}s", flush=True)
    vecs[i] = np.load(row)
json.dump(ids, open(f"{a.out}/ids.json", "w"))
np.save(f"{a.out}/vecs.npy", vecs)
print("DONE", flush=True)
