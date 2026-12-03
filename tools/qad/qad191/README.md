# tools/qad/qad191 — QAD combination screen 2^(5-1) at 2.5 bpw (#191)

Five QAD options screened on the 2.5 incumbent at a 1M gen-row budget, as switches on #181's trainer: low-rank adapters
(L), a block-wise stage first (B), DFlash2-tap hidden-state MSE (T), A8 fake quant (Q), and a calib-heavy data mix (D).
16 runs: L, B, T, Q in full, with D = L·B·T·Q. A 17th run is the D− scales-only reference. Every run trains the trunk
scales (#181 arm A). Rules: `RULES191.md` (800dd1e4). Plan: `plan191.json` (5992bbde, committed before any run).
Tracker: INDEX / LOG #191. **Runtime:** none, except L (adapter GEMMs in prefill and decode).

## Files

| file | what |
|---|---|
| `qad191.py` | the trainer: `tools/qad/qad181/qad181.py` copied, plus the flags `--lora` (L; adapter GEMMs in f32, `use_lora32`; adapters' Adam on the CPU), `--block-frac/--block-lr/--block-batch` (B; each layer in ≤ `--len`-token segments with its state carried, `layer_run`), `--taps/--tap-weight` (T), `--a8` (Q), `--mix50` (D). The served form's other pieces are `--emb` (token table) and `--ab` (GDN a/b). Modes: `--make-taps` (the bf16 teacher's tap states for a data order, on 2 cards), `--tapcal` (T weight calibration), `--check` (flag unit checks). With every flag off it gives qad181's loss exactly. |
| `emb191.py` | the served trellis token table decoded by the plugin oracle into a raw bf16 [V, E] file (w144's embref.py) |
| `run191.sh` | one job on box2 cards, with card locks; restartable |
| `queue191.py`, `start191.sh` | one worker per card. Each runs the plan's jobs in order (train, then the torch scores, then the served score for L-off arms). Claims and done markers live in `q/`. Restartable. |
| `tscore191.py` | the response: a checkpoint's student, with A8, scores a judge set's gen rows on the torch path |
| `eval191.py` | the served path: trained scales are applied to the virtual level, packed, and swapped into the incumbent's own hostd mix, then census and radiance. `cmp` compares torch rows with served rows. |
| `mkplan191.py` | writes `plan191.json` |
| `analyse191.py` | effects table (log-KL contrasts, per-document bootstrap), per-arm table, served-path table |

## Student (the 2.5 incumbent at the start: `v3s183-2.5-inc-01334`, hash 05022252c480908f)
The torch student mirrors the served model:
- trunk: virtual level `vl/inc2.5m` (vlevel.py from `ladder-src-mad`), mad codes int8-exact;
- head: mad R16 u2.875 (the donor's ourq source);
- token table: the K1.75 trellis table, decoded with the oracle;
- GDN a/b: w151's T4 weights;
- act: A8 for judging.

Gate: the control packed through `eval191.py` gives rows byte-identical to the incumbent's own mix (fe38).

## Running (box2, `/data/q27/w170`)
```
source env.sh
bash code/tools/qad/qad191/run191.sh taps-A 2,3 --make-taps $W/taps/A            # teacher taps, order A (and M: --mix50 191)
bash code/tools/qad/qad191/run191.sh tapcal 2 --taps $W/taps/A --tap-weight 1 --tapcal 4
python3 code/tools/qad/qad191/mkplan191.py plan191.json --tapcal runs/tapcal/tapcal.json --stream-A runs/check0/run.log --stream-M runs/taps-M/run.log
bash code/tools/qad/qad191/start191.sh 0 1 2 3                                    # the 17 runs + judging (touch q/STOP to stop)
python3 code/tools/qad/qad191/analyse191.py plan191.json . out191
```

## Results (LOG #191, 11-15)
Effects on KL (log contrasts over the 16 design arms, per-doc bootstrap): L **−0.68 %** [−1.09, −0.19], B **+4.09 %**
[+2.38, +6.47], T −0.16 % [−0.37, +0.07], Q +0.06 % [−0.03, +0.18], D **+3.39 %** [+1.02, +6.17]. The S-only reference is
0.872 of the untrained control (torch; 0.870 served). Torch reads 0.6–1.0 % above served on every arm. Scales-only stays
the recipe; L's gain does not pay for its +0.04–0.065 bpw. Tables: `data/qad191/tables.md`.

## Pitfalls met (11-15)
- Host RSS creeps ~0.3 GB a step a run without `MALLOC_MMAP_THRESHOLD_` (glibc heap; the per-segment CPU copies of the
  carried states). `run191.sh` sets it. With it, each run holds ~15 GB.
- bf16 adapters fault in a Tensile GEMM (the adapter weight gradient dA, K = segment rows) at fixed steps, on both
  hipBLASLt and rocBLAS. Hence the f32 adapters.
- The B stage cannot backprop a whole 8k window through one layer beside the student (OOM), hence `layer_run`. A
  1-token segment after a state takes GDN's fused-recurrent path, which has no backward, so `layer_run` cuts near-equal
  segments.
- The search's box2 pack home (`rad10-e157b/home-pack`) refuses codebook=mad at declare. `eval191.py --pack-home
  /data/q27/rad10-e157b/home` works, and its pack is byte-identical to the incumbent's served mix (rows equal on fe38).
