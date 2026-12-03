#!/usr/bin/env python3
"""run_arm.py TAG --wq DIR --arm KINDS [--seed N] -- one phase-1 run: scales (arm 0) + the extra fields KINDS
(comma list of lut, mono, gs, lr, zp, bias; '-' = none) on a fixed-code fake-quantized 0.8B; trains like w06 heal.py
(qad windows, early stop on held-out search docs), then scores the best held-out state on the scoring golden.
Output dir $W250_OUT/<TAG>/ : params.pt, train.jsonl, score.f32 (evalq format), result.json. Resumable; idempotent."""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w250lib as L
from w250lib import heal

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--wq", required=True); ap.add_argument("--arm", default="-")
ap.add_argument("--gold", default=os.environ.get("W250_GOLD", "/data/q27/w250/data/g08-search1"))
ap.add_argument("--out", default=os.environ.get("W250_OUT", "/data/q27/w250/phase1"))
ap.add_argument("--ntrain", type=int, default=1024); ap.add_argument("--len", type=int, default=2048)
ap.add_argument("--per-doc", type=int, default=8); ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--accum", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--trust", type=float, default=0.3); ap.add_argument("--eval-every", type=int, default=32)
ap.add_argument("--patience", type=int, default=4); ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--nheld", type=int, default=48); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lrmult", default="", help="field=mult,... (u,th,o,s,A,B,z,beta)")
ap.add_argument("--no-norms", action="store_true")
ap.add_argument("--gate", action="store_true", help="identity check + 4 timed windows, then exit")
a = ap.parse_args()
kinds = tuple(k for k in a.arm.split(",") if k and k != "-")
for kv in filter(None, a.lrmult.split(",")): k, v = kv.split("="); L.LR_MULT[k] = float(v)
out = os.path.join(a.out, a.tag); os.makedirs(out, exist_ok=True)
if os.path.exists(f"{out}/result.json") and not a.gate: print("done already"); sys.exit(0)
L.vram_cap()
meta = heal.Meta(heal.CAL); pools = json.load(open(heal.POOLS))["pool"]; assert len(pools) == len(meta.docs)
held = heal.heldout_items(meta, pools, a.gold, a.nheld, a.len, 1)
items = heal.qad_items(meta, pools, a.ntrain, a.len, a.seed, a.per_doc)
assert all(pools[i] == "qad" for i, _, _ in items)
print(f"{a.tag}: arm {kinds or 'scales only'}; {len(items)} train windows, {len(held)} held-out docs", flush=True)
tm, sm = L.load_models(); stu = L.Student(sm, a.wq, kinds, norms=not a.no_norms)
sm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); sm.train()
if "bias" in kinds: stu.calib_out_scale(meta, items[:4])
tea = heal.Teacher(tm)
print(f"{len(stu.P)} vectors, {sum(p.numel() for p in stu.P.values())} values ({stu.n_extra()} in extra fields), "
      f"extra {stu.extra_bpw():.4f} bpw over {stu.nw / 1e6:.0f}M trunk weights", flush=True)
ids, pos = meta.window(*held[0]); t = torch.from_numpy(pos).cuda()
with torch.no_grad():
    sm.eval(); y1 = stu.logits(stu.hidden(ids)[t[:64]])
    heal.MODE["bypass"] = True; y0 = stu.logits(stu.hidden(ids)[t[:64]]); heal.MODE["bypass"] = False
d = float((y1 - y0).abs().max()); print(f"identity: wrapped vs plain max |dlogit| {d:.3e}", flush=True)
assert d == 0.0, "not the identity at init"
if a.gate:
    sm.train(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    for it in items[:4]:
        ids, pos = meta.window(*it); (heal.window_kl(stu, tea, ids, pos) / 1000).backward()
    torch.cuda.synchronize(); print(f"GATE OK {(time.time() - t0) / 4:.2f} s/window peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    sys.exit(0)
t0 = time.time()
st = L.train(stu, tea, meta, items, meta, held, out, a, log=lambda s: print(s, flush=True))
stu.load_state(st["best_state"]); sm.eval()
torch.save({**st["best_state"], "meta": {"args": vars(a), "kinds": kinds}}, f"{out}/params.pt")
kld, top1 = L.score_golden(stu, a.gold, f"{out}/score.f32")
res = {"tag": a.tag, "arm": list(kinds), "wq": a.wq, "seed": a.seed, "steps": st["step"], "held_base": st["base_val"], "held_best": st["best"],
       "train_kl_last": st["hist"][-1]["train_kl"] if st["hist"] else None, "gold_kld": kld, "gold_top1": top1,
       "extra_bpw": stu.extra_bpw(), "n_extra": stu.n_extra(), "train_s": time.time() - t0}
json.dump(res, open(f"{out}/result.json", "w")); print("RESULT", json.dumps(res), flush=True)
