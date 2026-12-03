# w250-fmt: QAD-ready format fields (which extra trainable freedom helps QAD most), Qwen3.5-0.8B screen

Brief: `rad-local/workers/instr3/w250.md`. Report: `rad-local/workers/out/w250.md`. Built on `experiments/089-frozen-code-healing/w06-heal/` (heal.py: data, loss, student
wrapper, early stop; imported, not modified). All code here is new files; branch `exp/w250`.

## Files

| file | what |
|---|---|
| `w250lib.py` | the student with extra fields (arms 1-5b + unfrozen tensor X for phase 2), `train` (heal.train + per-field trust / lr), in-process golden scoring, paired bootstrap |
| `run_arm.py` | phase 1: one arm on one base quant; identity gate (bit-exact logits at init), train, score on the golden |
| `phase0.py`, `analyze0.py` | phase 0: NariQ gradients on the quantized model, measured one-tensor swaps, Spearman tables |
| `p2.py` | phase 2: `train` (X bf16 = P2 / MXFP4 STE = P4), `requant` (student-input Hessian + ourq / HEPH), `heal`, `swapk` (P1 at another K) |
| `quant.sh`, `mixk.py`, `mixfam.py`, `mkfakewq.py` | ourq on the 0.8B (mad codebook, ladder settings), mixed-K wq dirs (symlinks), smoke stand-in |
| `sched.py`, `mkjobs_*.py` | the 4-card queue (flock per card, restartable) and the job lists |
| `summ1.py` | phase-1 table |
| `sync.sh` | push the code to box2 (`/data/q27/w250/stage/code`) |

## Setup on box2 (rebuilt, nothing copied except small code)
0.8B from HF (`Qwen/Qwen3.5-0.8B`, 21 s). Scoring golden `g08-search1` re-cut from the calib golden with `mkgold.py` (same 173 doc / cap / score_from
as the 4070's, `g08-search1.docs`; 1 min). Input Hessians of the 0.8B: `hcollect.py` over all 4,789 calib documents (10.26M tokens) in 16 shards, summed
(`hsum.py`). Bases: `ourq.py --codebook mad --qtf2 --scaled-hessian --sigma-reg 0.025 --sigma-reg-in 0.005 --save-wq` (the V3 codebook; w06 used
i8), uniform K = 2, 2.5, 2.625, 3, 3.5, 4, 4.125, 4.5, 5, 6. The GDN delta rule runs on fla (flash-linear-attention 0.6.0, pip `--target` into
`/data/q27/w250/pylib`): 0.4 s per fwd+bwd window against 2.4 s on the torch fallback. Goldens and students use the same fla path.

## Design decisions (fixed before any phase-1 data)

**Arms** (all on every trunk linear, all start at the exact identity, checked bit-for-bit in `run_arm.py`):
0 scales (r, c, q/k/final norms; = w06's H1 student); 1 LUT: `W + sig * interp(u)(W)`, 256 knots over [-max|W|, max|W|], u = 0; 2 monotone map: 16 knots,
increments `dx * softplus(theta) / softplus(theta0)`, identity at init, endpoint offset o; 3 group scales: `W * exp(s)`, s[out, in/128]; 4 low-rank: rank 16,
`(sig / sqrt 16) A B`, A = 0, B ~ N(0, 1), as two extra GEMMs; 5 zero-point: per-row additive weight offset `sig * z[row]`; 5b per-output bias `sigma_y * beta`
(sigma_y = output rms measured on 4 windows). `sig` = the tensor's weight std, so one Adam lr (1e-3, w06's) fits all fields. Weight transforms run in fp32 and
are rounded to bf16 (the deployed model is bf16 W_eff, the same for every arm). Trust clamps are safety nets (see `TRUST`).

**Bytes** (brief's pricing): LUT 256 x 16 bit / tensor, monotone 16 x 16, group scales 8-bit log per 128 = 0.0625 bpw, low-rank fp16 `16 r (in + out)` bits per tensor
(0.329 bpw over the 150 trunk tensors, measured), zero-point / bias 16 bit per output. Equal-bytes controls for arms 3 and 4: scales-only QAD on a mixed-K base (a share of
the weights, by count, at K + 1/8 resp. K + 1/2, rest at K) with the same extra average bits (`mixk.py`).

**Data / scoring** (as w06): train = 1,024 qad-pool windows of <= 2,048 tokens (2 epochs, 4 windows a step = 512 steps), early stop on 48 search-pool docs not in the golden
(patience 4, eval every 32 steps), scores on `g08-search1` (166,155 scored rows) with the paired per-document bootstrap (2,000 resamples). The verify pool is never read.

**Pre-registered reading rules.**
1. Per K: ratio = KLD(arm) / KLD(equal-bytes baseline) on the golden, paired per-document bootstrap 95 % CI; the baseline is arm 0 for the ~0-byte arms (1, 2, 5, 5b) and the
   matching control for arms 3 and 4. The ranking is by the geometric mean of the two K's ratios; an arm "helps" only if its CI upper bound is < 1 at both K.
2. The noise floor of one heal is arm 0 at seed 1 vs seed 0 (different window order) at each K: differences inside that spread are not read.
3. A field whose gain over arm 0 is < 1 % is re-run once at field lr x 3 and x 1/3 (K = 2.5, picked by the early-stop slice, never the golden) and reported both ways.
4. Arm 6 = the best two arms of 1-5b by rule 1 (ties: fewer bytes). The top two (arm 6 included only if it beats both parts) are re-run on the Qwen3.5-2B.

**Phase 2 tensor choice** (fixed rule, not sensitivity): depth bands = layers 0-7 / 8-15 / 16-23, band middle = lo + 4 (4, 12, 20); per type the layer of that type nearest the middle
(tie: lower), the second tensor = the next layer of that type. Types / tensors: MLP gate (gate_proj) L4, 12, 20; MLP down L4, 5, 12, 13, 20, 21; attention q (q_proj, with its output gate) L3, 11, 19;
attention o L3, 11, 19; GDN in_proj_qkv L4, 12, 20; GDN out_proj L4, 5, 12, 13, 20, 21 = 24 tensors. P2 / P3 start X from the ORIGINAL bf16 weight (D = 0), so P2 starts at
"X unquantized" (the phase-0 swap) and trains against the others' real error.

## Rerun (box2)
```
./sync.sh                                         # code -> /data/q27/w250/stage/code (exllamav3-frac staged once into stage/exl3; env.sh sets the env)
python3 mkjobs_h.py; mkjobs_q.py; mkjobs_p0.py; mkjobs_p1.py; mkjobs_2b.py; mkjobs_p2.py p123|p456|p1k   # job lines TAG<TAB>cmd
python3 sched.py JOBS.txt                         # one job per card (flock /data/q27/locks/card<N>.lock), retries, restartable
./pull.sh phase1; python3 summ1.py data/w250/phase1 data/w250/g08-search1; python3 rank1.py data/w250/phase1/summary1.json
./pull.sh phase2; python3 summ2.py data/w250/phase2 data/w250/phase1 data/w250/g08-search1 data/w250/phase0
python3 analyze0.py data/w250/phase0; python3 summ1b.py data/w250/phase1b data/w250/g2b-search1
```
Extra lr runs (rule 3 and the K4 failures) were appended by hand as `run_arm.py ... --lrmult FIELD=MULT` jobs; the P2 lr pilot (`p2.py train --lrmult D=m`, L12 down, m = 1 / 4 / 16) picked D = 16.

## Results (12-03; report `rad-local/workers/out/w250.md`)
Phase 1 (0.8B, equal-bytes ratios K2.5 / K4): per-output bias 0.974 / 0.994 (does not replicate on the 2B), zero-point 0.988 / 0.998, monotone map 0.996 / 1.001, LUT 0.995 / 1.002, group scales 1.021 / 1.037, low-rank r16 1.32 / 1.30.
Phase 0: NariQ l_c vs swap-to-bf16 gain Spearman 0.92 / 0.88 / 0.95 (K2.5 / K4 / family mix). Phase 2 (K2.5, one tensor unfrozen): bf16-trainable X gains 3.5 % (MLP down), 2.1 % (gate), 2.2 % (GDN out), ~0 (attention q / o, GDN qkv);
re-quantized to the same K at equal bytes (student-Hessian ourq) 67 % of that is kept; MXFP4-STE and HEPH-K3 variants are no better than the EXL3 re-quant.
