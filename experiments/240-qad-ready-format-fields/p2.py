#!/usr/bin/env python3
"""p2.py STAGE TAG --wq BASE --key X ... -- phase 2: unfreeze ONE tensor X while every other trunk linear stays quantized.

stages
  train    X trainable (--mode bf16: P2 upper bound, fp32 master W0 + sig D, bf16 forward; --mode mxfp4: P4, straight-through
           onto the MXFP4 grid), scales (r, c, q/k/final norms) train as in arm 0 (X's own r / c only with --x-scales 1: the
           EXL3 format has su / sv, MXFP4 does not). Starts from X = the ORIGINAL bf16 weight (D = 0). Same data / lr / early
           stop as run_arm.py. Output $OUT/TAG/{params.pt, train.jsonl, score.f32, result.json}.
  requant  from the train stage: (1) input Hessian of X over 512 qad windows through the STUDENT (all other tensors quantized,
           scales as trained, X as trained): the asymmetric target of #87; (2) target T = c * X* * r (P3, scales folded) or the
           MXFP4-grid values (P5 / P6, --x-scales 0); (3) ourq.py (mad, K = --K) on that one tensor with the student Hessian
           (--codebook heph: experiments/226-heph-vs-mad, see heph.sh). Output $OUT/TAG/q/wq/X.safetensors.
  heal     base wq with X replaced by the requantized tensor (--wqx), scales initialised from the train stage (--from; X's own r / c = 0),
           a short scales-only heal (give --max-steps 128); scored on the golden. Output as train.
  swapk    P1 control: base wq with X replaced by DIR's X (a uniform quant of another K), a full arm-0 heal (--max-steps 0), scored.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w250lib as L
from w250lib import heal
from safetensors import safe_open
from safetensors.torch import save_file, load_file

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=("train", "requant", "heal", "swapk")); ap.add_argument("tag")
ap.add_argument("--wq", required=True, help="base wq dir"); ap.add_argument("--key", required=True, help="X, hf key without .weight")
ap.add_argument("--mode", choices=("bf16", "mxfp4"), default="bf16"); ap.add_argument("--x-scales", type=int, default=1)
ap.add_argument("--from", dest="src", default=None, help="tag of the train stage (requant / heal)")
ap.add_argument("--wqx", default=None, help="swapk / heal: a wq dir whose X replaces the base's (swapk: a uniform quant of another K; heal: the requant stage's q/wq)")
ap.add_argument("--K", default="2.5"); ap.add_argument("--codebook", default="mad")
ap.add_argument("--gold", default=os.environ.get("W250_GOLD", "/data/q27/w250/data/g08-search1"))
ap.add_argument("--out", default=os.environ.get("W250_OUT2", "/data/q27/w250/phase2"))
ap.add_argument("--ntrain", type=int, default=1024); ap.add_argument("--len", type=int, default=2048)
ap.add_argument("--per-doc", type=int, default=8); ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--accum", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--trust", type=float, default=0.3); ap.add_argument("--eval-every", type=int, default=32)
ap.add_argument("--patience", type=int, default=4); ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--nheld", type=int, default=48); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lrmult", default="", help="field=mult (D = the unfrozen weight)")
ap.add_argument("--hess-windows", type=int, default=512)
a = ap.parse_args()
for kv in filter(None, a.lrmult.split(",")): k, v = kv.split("="); L.LR_MULT[k] = float(v)
out = os.path.join(a.out, a.tag); os.makedirs(out, exist_ok=True)
if os.path.exists(f"{out}/result.json"): print("done already"); sys.exit(0)
L.vram_cap()
_idx = json.load(open(f"{heal.CKPT}/model.safetensors.index.json"))["weight_map"]
def ckw(key):
    n = key + ".weight"
    with safe_open(f"{heal.CKPT}/{_idx[n]}", "pt", device="cpu") as f: return f.get_tensor(n)

meta = heal.Meta(heal.CAL); pools = json.load(open(heal.POOLS))["pool"]
held = heal.heldout_items(meta, pools, a.gold, a.nheld, a.len, 1)
items = heal.qad_items(meta, pools, a.ntrain, a.len, a.seed, a.per_doc)
tm, sm = L.load_models(); tea = heal.Teacher(tm)

def overlay(dst, key, newfile):
    """wq dir = base's symlinks with tensor `key` replaced by newfile"""
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(a.wq):
        if not f.endswith(".safetensors"): continue
        d = os.path.join(dst, f)
        if os.path.lexists(d): os.remove(d)
        os.symlink(newfile if f == key + ".safetensors" else os.path.abspath(os.path.join(a.wq, f)), d)
    return dst

def drop_x_scales(stu, key):
    m = stu.lin[key]
    for s_ in "rc":
        stu.P.pop(f"{key}:{s_}", None)
    m._hr = m._hc = None

def finish(stu, st, kind, extra=None):
    stu.load_state(st["best_state"]); sm.eval()
    torch.save({**st["best_state"], "meta": {"args": vars(a)}}, f"{out}/params.pt")
    kld, top1 = L.score_golden(stu, a.gold, f"{out}/score.f32")
    res = {"tag": a.tag, "stage": a.stage, "key": a.key, "mode": a.mode, "steps": st["step"], "held_base": st["base_val"],
           "held_best": st["best"], "train_kl_last": st["hist"][-1]["train_kl"] if st["hist"] else None,
           "gold_kld": kld, "gold_top1": top1, **(extra or {})}
    json.dump(res, open(f"{out}/result.json", "w")); print("RESULT", json.dumps(res), flush=True)

def run_train(stu, extra=None):
    sm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); sm.train()
    st = L.train(stu, tea, meta, items, meta, held, out, a, log=lambda s: print(s, flush=True))
    finish(stu, st, a.stage, extra)

if a.stage == "train":
    stu = L.Student(sm, a.wq, ())
    uf = stu.unfreeze(a.key, ckw(a.key), a.mode)
    if not a.x_scales: drop_x_scales(stu, a.key)
    print(f"{a.tag}: X={a.key} {a.mode}, {len(stu.P)} vectors, x-scales {a.x_scales}", flush=True)
    with torch.no_grad():                                        # bookkeeping: X's weight at init vs the base's
        wb = stu.lin[a.key].weight.float(); wx = uf.weight(torch.bfloat16).float(); w0 = uf.W0
        rel = float(((wx - w0) ** 2).sum() / (w0 ** 2).sum()); relb = float(((wb - w0) ** 2).sum() / (w0 ** 2).sum())
    print(f"X weight error vs original: base quant {relb:.4e}, start {rel:.4e}", flush=True)
    run_train(stu, {"rel_err_base": relb, "rel_err_start": rel})

elif a.stage == "requant":
    z = torch.load(f"{a.out}/{a.src}/params.pt", weights_only=False)
    stu = L.Student(sm, a.wq, ())
    uf = stu.unfreeze(a.key, ckw(a.key), a.mode)
    if not a.x_scales: drop_x_scales(stu, a.key)
    stu.load_state(z); sm.eval()
    m = stu.lin[a.key]
    # (1) the student's input Hessian of X
    H = torch.zeros(m.in_features, m.in_features, dtype=torch.float32, device="cuda"); rows = [0]
    def hook(mod, inp):
        x = inp[0].reshape(-1, inp[0].shape[-1]).float(); H.addmm_(x.T, x); rows[0] += x.shape[0]
    hh = m.register_forward_pre_hook(hook); t0 = time.time()
    with torch.no_grad():
        for it in items[:a.hess_windows]:
            ids, pos = meta.window(*it); stu.hidden(ids)
    hh.remove(); print(f"student Hessian: {rows[0]} tokens, {time.time() - t0:.0f}s", flush=True)
    hd = f"{out}/hin"; os.makedirs(hd, exist_ok=True)
    k = m.in_features; iu = torch.triu_indices(k, k, device="cuda")
    save_file({"hessian_upper": H[iu[0], iu[1]].cpu().contiguous()}, f"{hd}/{a.key}.safetensors",
              metadata={"k": str(k), "rows": str(rows[0]), "layout": "upper", "linears": a.key})
    # (2) the target
    with torch.no_grad():
        W = uf.weight(torch.bfloat16).float()
        if a.x_scales:
            if f"{a.key}:r" in stu.P: W = W * stu.P[f"{a.key}:r"].exp()[None, :]
            if f"{a.key}:c" in stu.P: W = W * stu.P[f"{a.key}:c"].exp()[:, None]
    ck = f"{out}/ckpt"; os.makedirs(ck, exist_ok=True)
    save_file({a.key + ".weight": W.to(torch.bfloat16).cpu().contiguous()}, f"{ck}/t.safetensors")
    json.dump({"weight_map": {a.key + ".weight": "t.safetensors"}}, open(f"{ck}/model.safetensors.index.json", "w"))
    open(f"{out}/only.txt", "w").write(a.key + "\n")
    tgt_err = float(((W - uf.W0) ** 2).sum() / (uf.W0 ** 2).sum())
    here = os.path.dirname(os.path.abspath(__file__)); card = os.environ.get("CARD", "0")
    if a.codebook == "heph":
        # P6: the trained MXFP4 tensor re-encoded by HEPH's grid-aligned trellis (experiments/226-heph-vs-mad): the atoms z and e8m0 exponents are
        # the MXFP4 tensor's, K bits per weight replace the 4 atom bits; branch weight diag(H_student) / mean (paper eq. 4, 'std')
        assert a.mode == "mxfp4" and not a.x_scales
        sys.path.insert(0, os.path.join(here, "..", "226-heph-vs-mad")); import heph
        with torch.no_grad(): z_at, e_ex = L.mxfp4_parts(uf.master())
        assert torch.equal(z_at * torch.exp2(e_ex.float()).repeat_interleave(32, 1), W), "mxfp4 parts != the student's X"
        hn = (H.diagonal() / H.diagonal().mean()).cpu().numpy().astype(np.float32)
        R, Kd = z_at.shape
        zz = np.ascontiguousarray(z_at.cpu().numpy().reshape(R * Kd // 64, 64))
        wt = np.ascontiguousarray(np.broadcast_to(hn, (R, Kd)).reshape(R * Kd // 64, 64))
        t0 = time.time(); cw, _, _, bad, _, _ = heph.encode(zz, wt, float(a.K), 12, 64, 1)
        print(f"HEPH K{a.K} L12: {R * Kd / 1e6:.1f}M weights, {time.time() - t0:.0f}s, infeasible sequences {bad}", flush=True)
        What = torch.from_numpy(cw.reshape(R, Kd)) * torch.exp2(e_ex.float().cpu()).repeat_interleave(32, 1)
        os.makedirs(f"{out}/q/wq", exist_ok=True)
        save_file({"weight": What.half().contiguous()}, f"{out}/q/wq/{a.key}.safetensors")
        del stu, tm, sm, tea; torch.cuda.empty_cache()
    else:
        del stu, tm, sm, tea; torch.cuda.empty_cache()
        cmd = ["bash", f"{here}/quant.sh", f"{out}/q", a.K, "--only", f"{out}/only.txt", "--hin", hd]
        env = dict(os.environ, Q250_CKPT=ck, CARD=card)
        r = subprocess.run(cmd, env=env); assert r.returncode == 0, "requant failed"
    wqf = f"{out}/q/wq/{a.key}.safetensors"; assert os.path.exists(wqf), wqf
    w = load_file(wqf)["weight"].float().cuda()
    err_new = float(((w - W.cuda()) ** 2).sum() / (W.cuda() ** 2).sum())
    json.dump({"key": a.key, "K": a.K, "codebook": a.codebook, "hess_tokens": rows[0], "target_vs_orig_rel_err": tgt_err,
               "requant_rel_err": err_new}, open(f"{out}/result.json", "w"))
    print("REQUANT DONE", err_new, flush=True)

elif a.stage == "heal":
    assert a.wqx, "heal: --wqx DIR (the requant stage's q/wq)"
    z = torch.load(f"{a.out}/{a.src}/params.pt", weights_only=False)
    ov = overlay(f"{out}/wq", a.key, os.path.join(a.wqx, a.key + ".safetensors"))
    stu = L.Student(sm, ov, ())
    z2 = {"lin": dict(z["lin"]), "norm": z["norm"], "norm_form": z.get("norm_form")}
    if a.key in z2["lin"]: z2["lin"][a.key] = {"r": None, "c": None}      # X's scales were folded into the target
    stu.load_state(z2)
    run_train(stu)

elif a.stage == "swapk":
    newf = os.path.join(a.wqx, a.key + ".safetensors")
    ov = overlay(f"{out}/wq", a.key, newf)
    stu = L.Student(sm, ov, ())
    run_train(stu)
