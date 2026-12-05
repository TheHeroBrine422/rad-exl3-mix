# QAD on EXL3-V3 / KTQ-V1 quants — handoff (Hero, 12-05; for keptn trying it on Qwen4-35B-A3B)

What we did on Qwen3.8-27B (EXL3-V3 → V3.1), what worked, what didn't, the code, and what we'd change for an MoE. Numbers cite
`docs/experiments/INDEX.md` rows; details are in `docs/experiments/log/2026-11.md` / `2026-12.md` and `docs/design/archive/qad-v31.md`.

## 1. What V3.1 is (shipped, HF `Hero422/qwen3.8-27b-exl3-v3-rad`)
- **Scale-only QAD.** The trellis codes stay frozen; we train only the per-channel scales every EXL3 record already stores (`suh` / `svh`,
  parametrised as log multipliers `r` / `c`). No new tensors, no format change, zero runtime cost — the healed file is a normal V3 file.
- **Loss:** forward KL(teacher ‖ student) at T = 1, on **scored positions only** (assistant turns for chat / agent docs, every position
  for plain text: the gen mask, `tools/qad/qad181/genmask181.py`). Teacher = stored bf16 **top-512 logits** ("golden"), so no teacher on
  the GPU during training.
- **Forward in the serving numerics:** `--a8-int8` runs the A8 (int8 activations, a8g128) GEMM in the loop exactly as the kernels do.
- **Budget:** ~14.5M scored rows per size, one epoch, flat lr per size.
- **Result** (JN-calib median-document gain vs V3): 2.0 −13 %, 2.5 −7 %, 3.0 −3.5 %, 3.5 −2.2 %, 4.0 −1.2 % (#227 / #233 / #234; public reads
  report-only). Re-scored with the robust rule (#272): real gain at every size (pooled HL 0.82 / 0.88 / 0.94 / 0.96 / 0.97), but a handful of
  long / agentic docs get 2× worse (see §4).

## 2. The recipe (what we'd reuse)
| knob | value | evidence |
|---|---|---|
| lr (Adam on the log scales) | halves every 0.5 bpw: **2.0 5e-4 · 2.5 2.5e-4 · 3.0 1.2e-4 · 3.5 6e-5 · 4.0 3e-5**, flat | #223 grid fit; above it blow-up docs start (2.5 @ 8e-4, 3.0 @ 1.5e-4) |
| batch | our normal batch; **4× batch at equal rows was worse** (2.5: 0.986 vs 0.842 at 2M), raising lr didn't rescue it | #200, #220 |
| schedule | constant lr; early step-down hurt; cosine / linear no better | #220 |
| rows | still improving at 14.5M (median gain ∝ rows^0.4–0.6, no plateau) — more rows would likely help | #265 (w270) |
| data | teacher-written text matters: the model's **own generations** on broad prompts help generated-text judges and agent traces; student-written (on-policy) data is no better than teacher text; mix of calib-style text + teacher generations + agent traces | #216, plan231 |
| eps / trust region / weight-decay pull-back | defaults; trust region never binds; AdamW pull-back to the stored scales hurts (+4.6 % / +9.6 %) | #200 |
| checkpoints | keep-best on a held-out slice (not last step); judge on data never trained on | #227 |

NVIDIA's NVFP4 QAD report (notes at the end of `docs/design/archive/qad-ideas.md`) is a useful outside reference: full-weight QAD, KL T = 1,
weight lr 1e-6…1e-5 (RL-heavy models up to 1e-5–1e-4), 0.3–6B tokens to converge (2.5B for their 30B-A3B MoE), robust to data choice. Their
lrs are *weight* lrs — not comparable to our log-scale lr above.

## 3. Code (repo `rad-exl3-mix`, Apache-2.0)
- Trainer: **`tools/qad/qad220/qad220.py`** (README in that dir: every flag, defaults = the V3.1 recipe). Student = `tools/qad/qad/qmodel.py`
  (EXL3 records decoded with frozen codes, trainable `r` / `c`), data loader `tools/qad/qad181/data181.py`, outputs `scales/<key>.safetensors`
  + `params.pt` (folded back into the container by our pack step).
- Useful flags: `--compile-scales --compile-ew` (1.24×), `--a8-int8` (serving numerics), frozen prefix (automatic when early layers aren't
  trained: 1.6–2.15×), `--split-layers` / `--pipeline` for long context on two cards (`tools/qad/qad225/`), `--ema-params`, `--accum`.
- Queue / finals plumbing: `tools/qad/qadq/`, `experiments/233-finals-plan-change/`. Readouts: `tools/mix/robust_paired.py` (the HL rule).
- Hardware we used: R9700 32 GB cards; the 27B student fits one card with checkpointing; teacher logits precomputed (top-512).

## 4. Pitfalls we hit
- **Blow-up documents.** A few docs (often long agentic traces, or chat with human-written assistant turns) get much worse while the median
  improves; they cap the usable lr. Watch per-document ratios, not just the mean. A per-document gradient clip / down-weight is the obvious
  next fix (untested).
- **Mean vs typical document disagree** on close calls. Our rule now: Hodges–Lehmann of per-doc log KL ratios + a tail guard, two eval pools
  (`experiments/274-estimators/RULE-PROPOSAL.md`).
- **Gradient noise is high:** only ~1 % of scales carry a detectable signal (mostly later layers, attention q / o); the signal is low-rank.
- **Score only generated positions,** else user / tool text dominates the KL (73–83 % on our agent slices).
- **Small proxies mislead:** 0.8B results shrank to ~¼ on the 27B with occasional sign flips (#272). Confirm on the target model.

## 5. Beyond scale-only (research, unverified)
- **Free-then-requant** (#253 / #260, 0.8B K2.5, one seed): un-freeze a tensor's weights in bf16, train them against the quantized rest
  (weight lr ≈ 3e-5…6e-5 effective, 1024 steps), re-encode with the quantizer, repeat over a chain of tensors. Alternating this over six
  MLP-down tensors gave **−9 to −10 % vs a matched scale-only control** on the early-stop slice. Held-out reads, a second seed and any 27B
  check are still pending — treat as a lead, not a result. It changes the codes, which scale-only QAD can't.

## 6. For Qwen4-35B-A3B (MoE) — what we'd do
1. **Start from clean levels.** Requantize after fixing the exllamav3 small-M GEMV paths that ignore the cb-hash override (the routed
   experts' calibration forwards decode as mul1 at M ≤ 8). Consider bf16-model Hessians (one collection, reusable across levels).
2. **Teacher data:** generate the model's own answers (thinking on / off, tool calls) for a broad prompt set; store top-512 bf16 logits
   (the PLE / engram tables don't need to be on the training card if the teacher is precomputed). Hold out an eval split that is never
   trained on; score assistant turns only.
3. **What to train:** start with the dense parts' scales (attention, shared expert, GDN) and the routed experts' scales; keep routing
   teacher-forced or frozen (the router is bf16; don't train it in v1), keep PLE / vision / MTP frozen. Experts see few tokens each —
   expect noisier expert gradients; consider a lower lr for expert scales or training only hot experts first.
4. **lr:** start from our ladder at the file's bpw (e.g. K5.5 ≈ below 3e-5 — high-bpw files gain little, ~1 % at 4.0 for us); a short
   0.5M-row lr screen at 2–3 values first.
5. **Judge:** paired per-document HL + tail guard on a held-out pool, then a real benchmark read.

Questions: Hero (Discord) — slow on 12-05.
