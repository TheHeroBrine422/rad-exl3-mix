#!/usr/bin/env python3
"""phase0.py MODE ... -- phase 0 of w250: NariQ sensitivity (arXiv 2611.26157 sec. 2) vs measured swaps on the 0.8B.

  grad  TAG --wq DIR --ladder NAME=DIR,... [--nwin N]
        G = d(mean KL vs the bf16 teacher over scored rows)/dW of every trunk linear, taken ON the quantized model (wq DIR),
        summed over N qad windows (one backward each, fp32 accumulation). For every ladder member k (a wq dir, or 'bf16' =
        the original weights) and every tensor: ip = <G, W_c - W_k> (fp64) and the weight MSEs |W_c - W|^2, |W_k - W|^2.
        -> $OUT/nariq-TAG.json  {key: {"ip": {k: v}, "mse_c": .., "mse": {k: ..}, "n": ..}, ...}
  swap  TAG --wq DIR --to bf16|DIR --stride S --shard i/n [--keys FILE]
        measured: gold KL of the quantized model with ONE tensor at a time swapped to the original bf16 weights (or to the
        wq in DIR2), every S-th golden document. -> $OUT/swap-TAG-<to>.<i>of<n>.jsonl  (one line per tensor, resumable)
        (the first line is the unswapped base)
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w250lib as L
from w250lib import heal
from safetensors import safe_open
from safetensors.torch import load_file

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("grad", "swap")); ap.add_argument("tag")
ap.add_argument("--wq", required=True); ap.add_argument("--ladder", default="")
ap.add_argument("--nwin", type=int, default=256); ap.add_argument("--len", type=int, default=2048); ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--to", default="bf16"); ap.add_argument("--stride", type=int, default=3); ap.add_argument("--shard", default="0/1")
ap.add_argument("--keys", default=None)
ap.add_argument("--gold", default=os.environ.get("W250_GOLD", "/data/q27/w250/data/g08-search1"))
ap.add_argument("--out", default=os.environ.get("W250_OUT0", "/data/q27/w250/phase0"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); L.vram_cap()
tm, sm = L.load_models()
stu = heal.Student(sm, a.wq, layers=(1, 0), norms=False)          # substitution only: no scale parameters
keys = list(stu.keys)
# original weights straight from the checkpoint
_idx = json.load(open(f"{heal.CKPT}/model.safetensors.index.json"))["weight_map"]
def ckw(key):
    n = key + ".weight"
    with safe_open(f"{heal.CKPT}/{_idx[n]}", "pt", device="cpu") as f: return f.get_tensor(n)

if a.mode == "grad":
    meta = heal.Meta(heal.CAL); pools = json.load(open(heal.POOLS))["pool"]
    items = heal.qad_items(meta, pools, a.nwin, a.len, a.seed, 8)
    assert all(pools[i] == "qad" for i, _, _ in items)
    tea = heal.Teacher(tm); sm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); sm.train()
    for m in stu.lin.values(): m.weight.requires_grad_(True)
    acc = {k: torch.zeros_like(m.weight, dtype=torch.float32) for k, m in stu.lin.items()}
    nrows = 0; t0 = time.time()
    for j, it in enumerate(items):
        ids, pos = meta.window(*it); loss = heal.window_kl(stu, tea, ids, pos)
        (loss / 1000.0).backward(); nrows += len(pos)
        for k, m in stu.lin.items(): acc[k] += m.weight.grad.float(); m.weight.grad = None
        if (j + 1) % 32 == 0: print(f"{j + 1}/{len(items)} windows {time.time() - t0:.0f}s", flush=True)
    for k in acc: acc[k] *= 1000.0 / nrows                          # d(mean KL per scored row)/dW
    lad = [x.split("=", 1) for x in a.ladder.split(",") if x]
    res = {k: {"n": int(acc[k].numel()), "ip": {}, "mse": {}} for k in keys}
    for k in keys:
        Wc = stu.lin[k].weight.detach().float(); W0 = ckw(k).to(Wc.device).float()
        res[k]["mse_c"] = float(((Wc - W0) ** 2).sum()); res[k]["wnorm2"] = float((W0 ** 2).sum())
        res[k]["ip"]["bf16"] = float((acc[k].double() * (Wc - W0).double()).sum())
        res[k]["gnorm2"] = float((acc[k].double() ** 2).sum())
        for name, d in lad:
            Wk = load_file(f"{d}/{k}.safetensors")["weight"].to(Wc.device).bfloat16().float()
            res[k]["ip"][name] = float((acc[k].double() * (Wc - Wk).double()).sum())
            res[k]["mse"][name] = float(((Wk - W0) ** 2).sum())
    json.dump({"rows": nrows, "windows": len(items), "wq": a.wq, "tensors": res}, open(f"{a.out}/nariq-{a.tag}.json", "w"))
    print("GRAD DONE", a.tag, nrows, "rows", f"{time.time() - t0:.0f}s", flush=True)
else:
    from common import Golden
    g = Golden(a.gold); docs = list(range(0, len(g.docs), a.stride))
    i, n = map(int, a.shard.split("/"))
    if a.keys: keys = [x.strip() for x in open(a.keys) if x.strip()]
    mine = keys[i::n]
    outf = f"{a.out}/swap-{a.tag}-{os.path.basename(a.to.rstrip('/'))}.{i}of{n}.jsonl"
    done = set(json.loads(l)["key"] for l in open(outf)) if os.path.exists(outf) else set()

    @torch.no_grad()
    def score():
        from common import score_rows, doc_logsoftmax
        dec, head = sm.get_decoder(), sm.get_output_embeddings(); sm.eval(); s = c = 0.0
        for di in docs:
            d = g.docs[di]; tk, sf = g.doc_tokens(di), d["score_from"]
            for j, lq in doc_logsoftmax(dec, head, tk, sf):
                r0 = d["row0"] + j; nn = lq.shape[0]; top = g.top[r0:r0 + nn]
                kl, _ = score_rows(lq, torch.from_numpy(np.ascontiguousarray(top["id"])).cuda(),
                                   torch.from_numpy(np.ascontiguousarray(top["lp"])).cuda(),
                                   torch.from_numpy(np.asarray(g.rows[r0:r0 + nn, 2], np.float64)).cuda())
                gm = torch.from_numpy(g.gen[r0:r0 + nn]).cuda()
                s += float(kl[gm].sum()); c += int(gm.sum())
        return s / c, c
    fh = open(outf, "a")
    if "BASE" not in done:
        t0 = time.time(); kl, c = score(); fh.write(json.dumps({"key": "BASE", "kld": kl, "rows": c, "s": time.time() - t0}) + "\n"); fh.flush()
        print("base", kl, c, flush=True)
    for k in mine:
        if k in done: continue
        m = stu.lin[k]; keep = m.weight.data.clone()
        if a.to == "bf16": w = ckw(k)
        else: w = load_file(f"{a.to}/{k}.safetensors")["weight"]
        with torch.no_grad(): m.weight.copy_(w.to(m.weight.device).to(m.weight.dtype))
        t0 = time.time(); kl, c = score()
        with torch.no_grad(): m.weight.copy_(keep)
        fh.write(json.dumps({"key": k, "kld": kl, "rows": c, "s": time.time() - t0}) + "\n"); fh.flush()
        print(k, kl, f"{time.time() - t0:.0f}s", flush=True)
    print("SWAP DONE", a.tag, flush=True)
