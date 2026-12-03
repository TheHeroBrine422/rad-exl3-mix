# EXL3-V3 kernel performance: collected notes and open items (lead, 12-03, for w256)

Gathered from the docs, old worker reports, the backlog / TODO archives and the user's own requests in session history. Each item:
where it came from, and what is known. Nothing here is decided; it's the worker's starting list.

## The user's standing requirements (session history, 11-08 … 12-03)
- **Quality bar for perf changes:** whole-model KLD within ~0.1 % relative of the reference (user 12-03; AGENTS.md "rounding-level
  tier"); ≤ 1e-5 abs counts as exact. Changes worth more speed than 0.1 % KL costs come to the user as a quality-for-speed decision.
- **Measure end to end, not only microbenchmarks:** prefill (2k / 8k / 16k+) and decode (batch 1 / 4 / 8), **DFlash2 on and off**,
  **vision + DFlash2 e2e tests** included (user 11-12: "make sure the kernel perf todo includes e2e testing of vision and dflash2").
- **Read IQR-V4's kernels in full** (user, 11-0x and 11-13: "they do interesting small optimizations"; "read the entirety of the
  IQR-V4 kernels, they should be reasonably similar"): `references/radiance-latest/libr4d/r4d_gemm_iqr.hip`, `r4d_iqr_dec.h`,
  `r4d_gemm_8a8_prefill.h`, `r4d_gemm_fp8a8.hip`; our read: `rad-local/research/iqr-v4-kernels.md`, `docs/design/archive/kernel-opts.md`.
- **CPU / host overhead counts too** (user 11-1x: "we might have optimized enough that cpu work is a problem").
- **Smaller K not getting faster at decode** (user 11-1x) — the fractional / low-K decode price (below).
- **Decode-speed-oriented variants are OK as options** (user: "we may need a variant optimized for decode speed"; knapsack can carry
  speed per option) — but the kernel pass itself must not change stored bytes.

## Measured regressions in keptn's tree (w253, 12-03, dad1 RX 9070 XT; `rad-local/workers/out/w253.md`, `experiments/242-oot-equivalence/`)
- `exl3i_mad_gemv_kernel` `amdgpu_waves_per_eu(8,8)` (in `exl3i_mad.hip.h`): batch-1 decode with DFlash2 off **1.33× slower step**
  (23.6 vs 17.7 ms at V3 2.00 host-emb). `exl3i_a8_gemmd_kernel` (5,5) vs ours (6,6): **prefill −3–4 %**. Patch reverting both:
  `experiments/242-oot-equivalence/exl3i-waves-per-eu.patch` (byte-identical results; batch 4 / 8 then ~2 % faster than ours).
- **Unexplained:** DFlash2-on batch 4 / 8 step +2–4 % vs ours, not fixed by the patch (`exl3i_gemm_nt_kernel` attr removal = ~1 % of
  it) — the M = 32…64-row verify path.
- `qwen35_exl3` declares `chain_pays = RAD_CHAIN_ALWAYS` (chaining on with no drafter): measured not the cause of the GEMV gap.

## Left from the earlier perf passes (`docs/archive/radiance-plugin-notes/exl3i/PERF.md` "Left", w124 / w137 / w150)
- **Decode GEMV efficiency at K4:** small weights (gdn_z, attn_o, ssm_out, attn_k / v) at 140–385 GB/s vs gate_up's 540: per-launch fixed
  costs (KS last-arriver reduce, epilogue Hadamard, GSCR rotation) and launch gaps → **a layer-level fused decode** (one launch for a
  layer's GEMVs) or fewer VALU per value.
- **Decode at 3..16 rows on mad** (speculative verify, batches): an int8-WMMA tile that decodes each unit into fragment order (IQR's
  `iqr_m16` form) would make T 2–16 flat in T — relevant to the DFlash2-on batch gap above.
- **Producers / AQ for ssm_out** (behind the GDN gated norm) and the head (final norm): still quantise for themselves; an xb site would
  drop a launch. ssm_out producer WIP: fork branch `qc-exl3-v3-pf184` d2fb61c + WIP 42bed03 (+8 % gemm_us left, LOG #184-01).
- **Non-GEMV step costs IQR folds:** residual add (1.0 ms / step), q / k norm + rope + gate + kv_store, GDN qkv + z as one GEMV,
  gate_up silu·mul epilogue at prefill, a tiered head.
- **The mad head at K5** (1,615 vs 1,381 µs on the pre-pass): the one rate where it loses; not examined.
- **Asm decode in mul1 / mul1i8 / mul1i4** (only if those codebooks still ship): the scheduling loss mad's asm hash had (×1.37 at K2).

## From `docs/design/archive/kernel-opts.md` (IQR-V4 read, 11-05)
- P3 one activation-quant pass per sibling group (gate_up, q/k/v, GDN qkv/z) — partly done via AQ; check what's left.
- P4 fold suh upstream where exact (changes numerics: inside the 0.1 % bar? measure).
- P5 register-spill check (radiance measured 25–38 % slowdowns when the tile spills) — keptn's 0cde7e9 removed spills; re-check with
  the current compiler.
- P6 split finisher by arrival counter instead of a reduce launch.
- D3 fused producers: gate_up's last-arriving block writes silu·up·suh_down already rotated for down.

## Backlog / TODO-archive kernel items (w251 sweep N8)
- (a) **Decode scaling at batch 4–8** (int8-mad path goes compute-bound; an MXFP4→FP8 path reached ~600 tok/s at concurrency 8 vs 371).
- (b) **Decode kernels after radiance 1.17:** block-per-tile GEMV, split-K waves, barrier-free 16-token tile, gated act-quant in the gate_up
  epilogue.
- (d) GEMV epilogue / prologue fusions (residual add / norm / act-quant, gate_up silu); (e) act-quant fused into the rotation pass.
- (f) **saber-engine kernel read** (BACKLOG; never done).
- (g) small-output exl3i kernel for ssm_ab (~0.4 ms / step).
- (h) **decode price of finer K steps:** fractional-K trunk decode slower than integer (K1.875 18.26 vs K2 17.37 ms), fractional head plans
  +16–23 %, mixed packs 1–2 % slower (partly fixed #175: −3.6 % at K4.125); head tile layout split for fractional K (~0.3 % decode).
- Kernel timing sweep **M = 16–511** (is f16 really as fast below 512? the "17–511 band still uses the old kernel; measure the crossover",
  user-approved item from 11-1x).
- Earlier user-approved next steps (11-1x): **hide the decode pass** (next chunk's decode beside the current chunk's GEMM, est. ≤ 10 %;
  #175 refuted a 2-stream version — FUSE replaced it); **profile the rest of the step** (attention / GDN / head share grows as GEMMs get faster).

## Where things are
- keptn's tree: `/workspace/forks/radiance-exl3-oot` (branch `hero/performance-optimizations` off keptn `main` 6e3f284 = exl3-2.4.1-r3.2).
- Our old tree (reference for what we had): `/workspace/forks/radiance-exl3v3` (`exl3-v3`), frozen `qc-exl3-v3` 9a20d9be.
- w253 harness (build scripts, bench53.py, regress53.py, speed tables): `rad-exl3-mix/experiments/242-oot-equivalence/`, data `data/w253/`.
