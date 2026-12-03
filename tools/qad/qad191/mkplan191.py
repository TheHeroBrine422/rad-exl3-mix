#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkplan191.py OUT.json --tapcal TAPCAL.json --stream-A RUNLOG --stream-M RUNLOG -- (w170) #191's run plan
(RULES191), written before any arm runs: the student (the 2.5 incumbent at the start), the shared recipe, the five
factors' settings (L's init / lr, B's share / lr, T's weight from the calibration rule, Q, D's two data orders with
their realised shares), the 17 arms (2^4 in L, B, T, Q with D = LBTQ, + the D- S-only reference) with their flags
and seeds, in launch order (host RAM: smallest first), the judge sets and the analysis."""
import argparse, hashlib, itertools, json, re

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--tapcal", required=True)
ap.add_argument("--stream-A", required=True); ap.add_argument("--stream-M", required=True)
a = ap.parse_args()
W = "/data/q27/w170"


def stream(log):
    """the plan line of a qad191 run log: order, its sha1, steps, realised gen-row shares to the budget"""
    l = [x for x in open(log) if " plan: " in x][-1]
    m = re.search(r"main to step (\d+) \((\d+) rows\), decay from step (\d+).*order (.*?) \(sha1 (\w+)\); gen rows to the budget by corpus (\{.*\})", l)
    sh = json.loads(m.group(6))
    calib = sh.get("calib", [0, 0])[1]
    return {"order": m.group(4), "order_sha1": m.group(5), "last_step": int(m.group(1)), "rows": int(m.group(2)),
            "decay_from_step": int(m.group(3)), "shares": sh, "calib_share": calib, "xcorp_share": round(1 - calib, 4)}


tc = json.load(open(a.tapcal))
lam = float(f"{tc['ratio']:.1g}")                                # T weight: KL / T term of the untrained student, 1 significant digit
LORA_R, LORA_LR, BF, BLR, BB, MIXSEED = 16, 1e-4, 0.25, 1e-3, 4096, 191
arms = []
for L, B, T, Q in itertools.product((0, 1), repeat=4):
    Dv = 1 if ((-1) ** (4 - (L + B + T + Q))) > 0 else 0        # D = L.B.T.Q in +-1 coding
    arms.append({"L": L, "B": B, "T": T, "Q": Q, "D": Dv})
arms.append({"L": 0, "B": 0, "T": 0, "Q": 0, "D": 0, "ref": True})
for x in arms:
    x["name"] = f"L{x['L']}B{x['B']}T{x['T']}Q{x['Q']}D{x['D']}"
    f = []
    if x["L"]: f += [f"--lora {LORA_R}", f"--lr-lora {LORA_LR:g}"]
    if x["B"]: f += [f"--block-frac {BF:g}", f"--block-lr {BLR:g}", f"--block-batch {BB}"]
    if x["T"]: f += [f"--taps {W}/taps/{'M' if x['D'] else 'A'}", f"--tap-weight {lam:g}"]
    if x["Q"]: f += ["--a8"]
    if x["D"]: f += [f"--mix50 {MIXSEED}"]
    x["flags"] = " ".join(f); x["seed"] = 0
    x["ram"] = 2 * x["B"] + x["L"]                               # launch order: no B / L first, then L, then B, then L + B
arms.sort(key=lambda x: (x["ram"], not x.get("ref", False), x["T"], x["Q"], x["D"]))
P = {
    "experiment": "#191 QAD combination screen 2^(5-1) at 2.5 bpw (RULES191, commit 800dd1e4)", "by": "w170",
    "written": "2026-11-15, before any arm runs (US Central)",
    "student": {
        "incumbent": "v3s183-2.5-inc-01334", "size": 2.5, "assign_hash": "05022252c480908f",
        "assign_sha256": "c69c54266f4c73b485f71d7277081ddb5c1bbaaea27e905bac342eeb9c728b9f",
        "source": "lead-srch/run/drv/state.jsonl line 6453 (last 2.5 incumbent event, 11-14 23:56:16 CST; of v3s183-2.5-pair-01153)",
        "mix": "tools/search/v3/menu.py eval_mix with driver.json base V3-T4: 336 trunk weights from 22 mad levels q27v3-635bac02-k*-mad "
               "(K1.375-4.5), head donor /data/q27/w158/heads/hd-u2.875.rad, token table donor /data/q27/emb/trellis/emb-t-i8-K1.75.rad, "
               "act a8g128 on every trunk weight; box2 copy of the hostd mix file /data/q27/srch183/mixes/v3s183-2.5-inc-01334.mix",
        "torch_student": {
            "trunk": f"{W}/vl/inc2.5m (vlevel.py from /data/q27/ladder-src-mad: every trunk tensor byte for byte from its level's final/, "
                     "= the search's packs-mad planes (w162 #185 identity); mad codes held int8-exact, 400 linears)",
            "head": f"{W}/heads/K2.875 (= ds8 /data/q27/heads/q/R16s003mad/K2.875, the donor's source; sha256 1d4581e4...; R16 rows, perm /data/q27/w119/perms/R16.npy), frozen",
            "token_table": f"{W}/emb/t1.75.bf16 (emb191.py: the oracle rows of /data/q27/emb/trellis/t-i8/K1.75/src, mul1i8), frozen",
            "gdn_ab": f"{W}/ab/ab-T4.safetensors (= ds8 /data/q27/mad/ab/ab-T4.safetensors, w151's T4 a / b, the base's ssm_ab), frozen",
            "rest": "the bf16 checkpoint (norms, conv, A / dt), frozen"}},
    "recipe": {
        "trainer": "tools/qad/qad191/qad191.py (qad181.py + flags), run191.sh, one R9700 a run, box2",
        "budget_gen_rows": 1e6, "V": 24, "Q": 1024, "cap": 8192, "gen_rows_only": True, "lr": 1e-3, "warmup_steps": 8,
        "schedule": "WSD, linear decay to 0 over the last 20% of the (end-to-end) budget", "adam": [0.9, 0.99], "trust": 0.3,
        "gauge": "#89 (down_proj r, v_proj c fixed)", "S": "every arm trains the trunk suh / svh log multipliers (#181 arm A)",
        "fixed_eval": "--fixed-eval 30000 --fe-seed 2181: #181's 38 held-out qad-pool docs, removed from every arm's training data",
        "monitor": "none (no search-pool reads)", "data": "w154's goldens (xq-c00..39, xc8k-b3-c0..4, tr32k) + gen masks, calib qad pool"},
    "factors": {
        "L": {"minus": "off", "plus": f"--lora {LORA_R} --lr-lora {LORA_LR:g}", "init": "A [r, k] ~ N(0, 1/k) seeded per linear (index), B [n, r] = 0, f32",
              "lr": f"{LORA_LR:g} (#165's adapter lr), same WSD shape as the scales, no clamp; Adam on the CPU (masters f32)"},
        "B": {"minus": "off", "plus": f"--block-frac {BF:g} --block-lr {BLR:g} --block-batch {BB}",
              "what": "block stage on the documents of the plan's first 25% of the budget's gen rows (one layer at a time, inputs = the "
                      "student's own trajectory from the served token table, targets = the bf16 checkpoint layer on the bf16 trajectory, per-token "
                      "relative MSE, fresh Adam per layer, warmup 2 batches, decay to 0 over the last 20% of the batches, one pass); then the "
                      "end-to-end stage on the remaining plan steps (fresh Adam, own warmup 8 and decay over its last 20%) to the same 1M end"},
        "T": {"minus": "off", "plus": f"--taps {W}/taps/{{A|M}} --tap-weight {lam:g}",
              "what": "+ weight x sum over the segment's gen rows of mean over taps of |s - t|^2 / |t|^2, taps = layers 5/19/33/47/61 outputs "
                      "(DFlash2 target_layer_ids), teacher = the bf16 checkpoint (stored per data order by --make-taps)",
              "weight_rule": "KL / T-term ratio of the untrained student over the first 4 plan steps of order A, rounded to 1 significant digit",
              "calibration": tc, "weight": lam},
        "Q": {"minus": "off", "plus": "--a8", "what": "a8g128 fake quant on every trunk linear's input (STE), #181 arm Q"},
        "D": {"minus": "#181's order (seeded shuffle of all documents, seed 0)", "plus": f"--mix50 {MIXSEED} (half calib qad pool, half xcorp by gen rows)",
              "streams": {"A": stream(a.stream_A), "M": stream(a.stream_M)},
              "note": "RULES191 calls D- '80 % xcorp, 20 % qad pool'; #181's order realises the calib share shown in streams.A (by gen rows to the budget)"}},
    "design": "2^4 in L, B, T, Q; D = L.B.T.Q (+-1 coding; resolution V); + the D- S-only reference (17th)",
    "arms": arms,
    "judge": {
        "sets": {"x181g": "/data/q27/w154/slices/golden-x181g", "fe38": f"{W}/slices/sub-fe38"},
        "sets_note": "x181g: 150 fresh xcorp pieces, gen rows (152,007); fe38: #181's 38 held-out qad-pool docs, first 2,048 tokens, "
                     "calib's official gen rows (31,147; mksub.py drops the last row of the 4 docs longer than 2,048)",
        "response": "per arm: mean KL over the gen rows of both sets pooled (torch path with A8: tscore191.py, carried 2,048-token segments); "
                    "also each set alone",
        "served": "L-off arms + the untrained control through eval191.py (the incumbent's mix with the pack of the trained level); torch vs served "
                  "on the S-only reference; gate: the control's pack path vs the incumbent's own mix (fe38)",
        "template": "/data/q27/srch183/mixes/v3s183-2.5-inc-01334.mix", "host": "/data/q27/srch183/host.json", "gate_set": "fe38",
        "analysis": "analyse191.py: main effects and two-way interactions as contrasts of log KL over the 16 arms (mean at + minus mean at -), "
                    "95% CIs by a per-document bootstrap (documents resampled within each set, jointly across all arms, 2,000 replicates, "
                    "seed 0); every arm vs the reference (paired ratio, same bootstrap); a factor helps if its main effect's CI is below 0"},
}
s = json.dumps(P, indent=1)
open(a.out, "w").write(s + "\n")
print(f"{a.out}: {len(arms)} arms, T weight {lam:g}, sha256 {hashlib.sha256(s.encode()).hexdigest()[:16]}")
