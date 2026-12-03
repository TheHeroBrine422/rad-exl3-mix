# #181 rules: QAD scale-up, arm A with much more data (w154, pre-registered)

Written 2026-11-13 ~10:20 PM CST, before any #181 training step or score. Committed alone before the first run;
amendments are appended below with a time and a reason, never edits of the text above them.

## Question
How far does #165's arm A (trunk suh / svh log multipliers on frozen codes, the mix's quantized head frozen) go with
one epoch over tens of millions of stored bf16 golden positions instead of the pilot's ~1 M, on a **searched** mix
(what ships), does the relative gain depend on size or on the mix being heterogeneous, and what does it cost?
**Runtime: none** (same codes, same container layout and kernels; only the stored f16 suh / svh change).

## Start points (mixes)
- **inc2.5** = the #171 2.5 incumbent `v3s171-2.5-block-00626` (mul1i8 trunk from 15 levels `q27v3-144dd6e1-k*-i8`
  with swj scales 6c57a3d1, box2 `/data/q27/ladder-src/<level>/final`), R16 head `u2.75` (ds8 `heads/q/R16s003/K2.75`,
  donor `hd-u2.75.rad`). Served form = the incumbent's hostd .mix + `act <w> a8g128` on every trunk weight + the bf16
  embedding (`emb-bf16.rad`) over V2 3.00 (w149's #178-03 recipe; GDN a/b bf16 as in the incumbent).
- **2b:** the #171 incumbents at 4.0 (`v3s171-4-block-00420`) and 6.0 (`v3s171-6-explore-00372`), each with its own
  head pick, same served form; and the **uniform control u2.5** = level `q27v3-144dd6e1-k2.5-i8` (final, swj) for every
  trunk tensor with inc2.5's head / embedding / act modes (only the trunk allocation differs from inc2.5).
- A mix's trunk is built as one "virtual level" (`vlevel.py`: each tensor's trellis / suh / svh / mul1 copied byte for
  byte from the level the mix picked it from) that the student loads and the judgement packs (one exact-name recipe rule
  per trunk weight with its own rate).

## Data (training only; never judged on)
- xcorp: 40 xq chunks (gold4, top-256; xq-c00..39, 40.0 M tokens, 8k pieces) + 5 xc8k-b3 chunks (gold3, top-512);
  own traces: 4 tr32k chunks (gold3, top-512, 32k turn-aligned chunks; ds8 / box2 count as ours); calib: the qad pool
  of pools-v3 (the published whole-calib golden, top-512, gen rows only). Copies of every chunk on both ds8 and box2
  `/data/q27/w154/gold/` (rsync over the 10 GbE link, byte-identical).
- Loss: the challenge scorer's KL on the top-K + tail cell (`qad.chunk_kl`; the tail cell is the mass outside the
  stored K ids, so K 256 and K 512 rows use the same formula; checked: p summed over the K ids + tail = 1.00000 on
  every chunk). No per-document weighting: copy-heavy agentic / tool pieces cost the 2.5 student 1–3 nats a row (smoke
  test) and weigh in by their KL, as in the scorer.
- **Window policy:** every document from its start up to 8,192 tokens (every xcorp piece whole; the 32k trace chunks'
  first 8,192 tokens, ~44% of their positions; calib docs capped at 8,192). Documents are cut into segments that carry
  the student's state (attention KV, GDN recurrent and conv state) from the segment before, detached (truncated
  backprop: the gradient does not flow into earlier segments). 24 virtual streams × 1,024 positions a step (24,576
  positions a step): stream s trains on documents s, s + 24, ... of one seeded global shuffle over all documents of all
  corpora (mixed by document, so every step mixes corpora in proportion to their size) and continues its current
  document across steps. The plan does not depend on the number of cards. Gate (box2, before this text): a 2,048-token
  window vs 1,024 + 1,024 with the carried state agree to bf16 shape noise (xcorp doc: the carried half differs less
  than the no-carry first half, median |Δ| 4e-5 vs 3e-4 a row).
- Single epoch: no document is trained twice; the data hold ~51 M positions, the last budget is 48 M.

## Fixed settings
Adam (0.9, 0.99), lr 1e-3, 8 warmup steps, |log| ≤ 0.3 clamp, gauge as #89 (down_proj r, v_proj c fixed), seed 0,
student: int8 codes, f32 scales, bf16 activations (f16-activation path; the served form runs A8), GDN causal conv
`shift_conv1d`, the bf16 embedding (= the served one), the mix's R16 head frozen. Data-parallel, one whole student a
card, grads summed with gloo, the same Adam step on every rank (parameter checksums compared at every checkpoint).
**Schedule (warmup-stable-decay):** constant lr, linear decay to 0 over the last 20% of a budget. For budgets
T = 1, 4, 16 M a branch forks the main run where it has seen 0.8 T positions and decays to 0 at T on the same data; the
main run decays over 38.4 → 48 M. Checkpoint T = a one-epoch run of budget T (it has seen exactly the first T positions).

## Judgement (served path)
- Per checkpoint: the scales applied to the virtual level (`rxq.swj apply_level`: suh *= r, svh *= c, f16 as stored),
  packed (rad-convert, `--no-error`, the per-tensor recipe), mixed into the served form above, census (`tools/store/census.py
  --expect-act a8g128 --expect-codebook mul1i8 --expect-emb 'plain - bf16'`), scored with radiance rad10 (bf16 KV,
  max-model-len 16384) on
  - (c) `golden-verify27-w114` (82 clean verify docs, the pilot's ver slice: its 3rd use, role check), and
  - (x) `golden-x181`: 150 fresh xc8k-b2-c2 pieces (pickx, seed 181, 174,257 scored positions), excluding every xcorp
    document of any earlier slice's x part AND every document with a piece in the training chunks.
- The **control** = the unhealed virtual level through the same path (pack → mix → census → score). Gate before any
  healed score: the control with the base (V2) embedding scored on golden-s171d reproduces w147's B rows of the same
  incumbent byte for byte (box2), i.e. the virtual-level pack is the incumbent's trunk.
- Readouts: ratio healed / control per slice with a 95% document-bootstrap CI (`healeval.py cmp` arithmetic, 2,000
  resamples, seed 0), docs better / worse; adjacent checkpoints T_k / T_{k−1} the same way; per position bin
  (`posci.py`).
- **A checkpoint gains over another** if the c ratio's CI is below 1 and the x ratio is below 1 (the pilot's rule).
- **"Still learning"** signal: the running training KL (each batch unseen before its update), EMA 0.95 per step and
  per corpus (xq / xc8k / tr32k / calib), logged per step; and the monitor (32 search-pool calib docs, first 2,048
  tokens, the pilot's monitor rule; report only, never a pick).
- **Recommended budget per size** = the largest budget T whose checkpoint gains over the next smaller one by the rule;
  if 48 M gains over 16 M, the curve has not saturated and that is reported.

## 2b (other sizes, uniform control)
inc4.0, inc6.0, u2.5: the same recipe (data order, settings) at a 4 M budget (WSD to 4 M, no branches), unless the
inc2.5 curve has scored ckpt-16M vs ckpt-4M before 2b launches and it gains by the rule: then 2b uses 16 M (decided and
logged before their launch). Each judged healed / its own control on c and x. Readout (descriptive): the ratio per
size and inc2.5-4M vs u2.5-4M (relative gain on a heterogeneous vs a uniform trunk).

## 3 (adapters, conditional)
Only if ckpt-16M gains over ckpt-4M by the rule: an adapter arm (rank 8, then 16 if memory allows on one card) at the
same budget as the comparison point, warm-started from inc2.5's ckpt at that budget, judged on the torch path vs that
checkpoint, size-adjusted (+bpw of the adapters at int8 and bf16, decode cost as w125 estimated); rules appended as an
amendment before it launches.

## Cards / hosts
box2 cards 0, 2, 3 (w152 holds card 1) and ds8's 8 cards after w151's ladder (never a card w151 holds; locks
`/data/q27/locks/card*.lock`). The run may move between hosts at a saved step (same plan, any card count); the pack /
mix / score steps take conv + ram locks as hostd does.

## Reported
The curve (KL ratio vs control and adjacent ratios vs budget, CIs, both slices), the running training loss and
monitor curves, positions/s and card-hours per budget, card-hours per size at the chosen budget, a V3.1 recommendation
(budget per size; adapters yes / no). Ledger: training qad-pool docs (role train), monitor docs (monitor), the verify
slice's 3rd use (check).

## Amendments

### Amendment 1 — 2026-11-13 11:30 PM CST, before any healed score (data: the board's rows only)
**Why.** The first main run (box2, 10:13 PM, 41 steps) read its 1 M checkpoint's monitor at 0.0658 vs 0.0639 at step 0
(+3 %, the pilot gained −10 % at this budget) and its running training KL climbed to 0.5–0.9 (xcorp) and 1–3 nats a row
(traces) while calib stayed at 0.02–0.04. Checks (box2 / ds8 card 7, data in `data/qad181/diag/`):
- served path = student: radiance on the inc2.5 control vs the torch student on the same rows, 2.4682 / 2.4724 (6 trace
  starts), 3.7908 / 3.7912 (an agentic xq piece); the released V2 3.00 / 4.00 read 2.12 / 1.43 there (p99 24.8 / 23.2).
- an independent bf16 reference (the checkpoint in torch, one layer at a time, `bf16ref.py`) reproduces the official calib
  golden to ≤ 0.02 nats a row (3 calib docs), but differs from the trace / agentic goldens by > 1 nat on 2.6–12 % of
  rows (max 36): ordinary pieces (arxiv, web, 10 xq-c30 docs) agree (≤ 2.7, 0.01 % of rows).
- on the official calib golden's own agentic documents (swe-rebench, nemotron-swe, attrs / click traces, first 4,096
  tokens) the same split holds: its gen rows (the board's) agree with the bf16 reference (929 rows, max 0.02) while its
  non-gen rows do not (23,641 rows, 2.5 % > 1 nat, max 32). The challenge README says why: only the tokens the model writes
  are scored (`gen.u8`); in system / user / tool-result turns the bf16 distribution is arbitrary and "would carry most of
  the KL while saying little about a quant".
- gold3 / gold4 (and night1105's goldens, and pickx's x parts: gen all ones) were recorded without a gen mask, so the
  first run trained on those prompt-side rows. The goldens themselves are not corrupt.

**Changes (everything else as above).**
- Training rows = the board's rows: a gen mask per chunk rebuilt from its tokens with the README's rule
  (`genmask181.py`: plain text all; chat = each assistant turn's body through its `<|im_end|>`; a piece starting inside a
  turn: 0 until its first header). Check: rebuilt from calib's tokens it equals calib's official gen.u8 on all
  10,254,542 rows (0 differ). Non-gen tokens stay in the windows as context (segments / streams unchanged).
- Data: 30,747 documents, **42.10 M gen rows** (49.62 M tokens) at cap 8,192: xq 33.59 M, xc8k-b3 4.36 M, tr32k 0.84 M,
  calib qad 3.31 M. **Budgets 1 / 4 / 16 / 40 M** gen rows (48 M no longer exists in the data); WSD branches and decay as
  above (the main run decays over 32 → 40 M). Documents need ≥ 16 gen rows in their first 8,192 tokens.
- Judging x part: golden-x181 scored over its gen rows (`golden-x181g`: the same rows, gen.u8 rebuilt by the rule:
  152,007 of 174,257). c (verify27-w114, calib's official gen) unchanged; it is that slice's **4th** use (the rules'
  "3rd" was a miscount: #165 used it twice).
- The first run (`runs/inc2.5`, unmasked) is not a result: it is reported as the evidence above and deleted from the
  plan; the new main run starts from step 0 (`runs/inc2.5g`, same seed and settings).
- 2b runs and their judging use the same masks.

### Amendment 2 — 2026-11-14 12:05 AM CST, before any #181 score (an extra arm: calib-only data at 1 M)
**Why.** The gen-masked main run's 1 M checkpoint reads +4.3 % on the monitor, all of it one document (calib 1577,
wildchat, 313 gen rows, 0.30 → 0.86 a row; 30 of 32 monitor docs better, the rest −5.7 %), while on 60 unseen xq-c39
documents (gen rows) it gains −8.7 %. A 1 M replication of the pilot's data with this trainer (`runs/pilotrep`: calib qad
pool only, first 2,048 tokens, 8 streams × 1,024 a step, WSD to 1 M, box2 cards 2-3, launched 11:40 PM CST as a trainer
check) reads −6.5 % on the monitor at 254 k rows. Whether the xcorp-heavy mix or calib-only data serves the board's
distribution better at equal budget is a V3.1 design question the curve alone cannot answer.
**Change.** Arm **P1M** = `runs/pilotrep`'s 1 M result, judged exactly like the checkpoints (served path, c + x181g,
paired vs the same control). Readouts: P1M / control (the rule) and P1M / ckpt-1M (descriptive: same budget, different
data; "data matters" only if the c CI excludes 1 and x has the same sign). The main run's checkpoints, rules and
budgets are unchanged; the main run continues (resumed at step 40 on card 0, 3 cards after P1M).

### Amendment 3 — 2026-11-14 2:25 AM CST, before arm Q runs (lead note 11-13 9:25 PM: arm Q, A8 in the loop)
**Arm Q** = the main recipe (same data, order, seed, settings, gen rows) on inc2.5 at a **4 M** budget (WSD to 4 M, no
branches) with every trunk linear's GEMM input fake-quantized as the served A8 path does (`qad181.py --a8`: per row and
128-group absmax / 127 int8 rounding of the suh-scaled, hadamard-rotated input, straight-through gradient; the head
stays f16 as served). Judged like the checkpoints. **Q beats A** if Q / ckpt-4M has a c CI below 1 and x below 1 (the
B / C rule); else A stands. Runs on whatever cards are free after the 2b controls (never w151's / w156's). Arm T
(DFlash2-tap MSE) is not run in #181 (it needs the bf16 teacher's tap states beside a one-card student; noted for later).

### Amendment 4 — 2026-11-14 2:50 AM CST, before any screen run (lead notes 11-14 1:05–2:30 AM CST, user decisions)
**Why.** User (via the lead): optimize convergence before scaling; at the 4 M read, stop the main run if calib is still
rising or the gain is unclear. At 4 M the calib side is flat (monitor 2 M 0.0582 / 4 M 0.0585; the 4 M checkpoint vs
1 M on verify c 0.996 [0.986, 1.010]; per-step calib training KL spiky, single hard documents). The main run is stopped
at main step 247 (STOP file; its 1 M / 4 M checkpoints stand) and resumes later with the screen's winner. The 2b inc4.0
run (1 step at lr 1e-3, no screen) is discarded.
**2.5 screen (6 runs, 1 M each, inc2.5):** lr {1e-3, 3e-4, 1e-4} × data mix {A = the main mix (all corpora, gen rows),
B = calib qad pool only (gen rows, cap 8,192)}; WSD to 1 M (constant, linear decay over 0.8 → 1 M), V 24 × Q 1,024, seed 0,
everything else as the main recipe. **Fixed eval set** (`--fixed-eval 30000`): calib qad-pool documents (seeded shuffle,
seed 2181, ≥ 200 gen rows in their first 2,048 tokens) up to ~30 k rows, removed from the training data of all six
runs, scored (first 2,048 tokens, per document) every 10 steps and at the end; the 32-doc monitor as before.
**Pick:** the run with the lowest fixed-eval KL at its decayed 1 M end replaces the main recipe (lr, mix) only if its
paired per-document ratio vs (1e-3, A) on the fixed set has a 95 % document-bootstrap CI below 1 and its monitor ratio is
below 1; otherwise (1e-3, A) stays. Verify / x181 are not used for the pick.
**4.0 / 6.0 lr screens (lead note 1):** lr {1e-3, 3e-4, 1e-4} (6.0 also 3e-5), 1 M each, with the 2.5 screen's mix, the same
fixed eval set and monitor; the lowest fixed-eval KL at the decayed end is the lr of that size's 2b arm (4 M, as above).
**Cards:** box2's four cards (ds8 goes to the search after the ladder, lead 2:30 AM); single-card runs side by side.

### Amendment 5 — 2026-11-14 4:20 AM CST, after the screen's first four runs, before any 3e-3 data
The first four screen ends (fixed eval, decayed 1 M): 1e-3 / A 0.05879 (best), 1e-3 / B 1.010 [1.003, 1.019], 3e-4 / A 1.011
[1.004, 1.019], 1e-4 / A 1.033 [1.023, 1.043] (ratios vs 1e-3 / A). The best lr is the grid's top edge, so one run is added:
**lr 3e-3, mix A** (same settings, same fixed eval and monitor), judged by amendment 4's pick rule as a seventh screen
run. The two remaining runs (3e-4 / B, 1e-4 / B) run as planned. If 3e-3 wins, the 4.0 / 6.0 lr screens add 3e-3 too.

### Amendment 6 — 2026-11-14 7:55 AM CST, before any 6.0 screen run (the 6.0 lr grid)
At 4.0, lr 1e-3 ended its 1 M screen run **worse** than base on the fixed eval (0.00846 vs 0.00827, +2.3 %; monitor 0.0137 vs
0.0080) and lr 3e-4 sits at base at step 20 (0.00828). 6.0's KL is ~10× smaller again (control c 0.00057), so the 6.0 grid
moves down: **{1e-4, 3e-5, 1e-5}** instead of {1e-3, 3e-4, 1e-4, 3e-5}. Pick rule unchanged (lowest fixed-eval KL at the
decayed 1 M end); if no 6.0 run beats base on the fixed eval, the 6.0 arm is reported as "no gain at 1 M" and not run at 4 M
(likewise 4.0).
