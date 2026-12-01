# w248: how much the 27B sliding window matters on long-license (reference with the window widened to 32768)
import json, numpy as np, torch
from sentence_transformers import SentenceTransformer
torch.set_num_threads(30)
T = {t["id"]: t for t in json.load(open("texts.json"))}
m = SentenceTransformer("hf/27b-st", device="cpu", model_kwargs={"torch_dtype": torch.float32}, config_kwargs={"sliding_window": 32768})
print("sliding_window", m[0].auto_model.config.sliding_window, flush=True)
v = m.encode([T["long-license"]["text"]], batch_size=1)[0]
r = np.load("ref/27b/rows/long-license.npy")
print("cos(no-window ref, ref) =", float(v @ r / np.linalg.norm(v) / np.linalg.norm(r)), flush=True)
