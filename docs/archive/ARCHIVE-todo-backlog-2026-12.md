# Archive: TODO / BACKLOG text removed in the 2026-12 cleanup (DRAFT, w251)

Verbatim extracts (copied by script from the originals as of 2026-12-02) of entries that have **no record in INDEX.md / LOG.md**
and were dropped from `TODO.draft.md` / `BACKLOG.draft.md`. Each block header gives the original file and line numbers. The TODO
extracts are only non-private ones; TODO entries that quote private DMs / chats or host addresses (TODO:653-658, 661-672, 675-680,
750-752, 823-826, 937-940, 1126) stay only in the original `rad-local/TODO.md` (git-ignored): keep that file (e.g. as
`rad-local/TODO-archive-2026-12.md`) when the draft replaces it.

## BACKLOG:151-155 — head refinement / blocked sub-1 (stale; superseded by uniform R16 heads, INDEX #155-#157)

```text
- [ ] **Later, during search/convergence: refine the head locally** (user idea, 2026-11-01): once the stream settles
      on a head budget, search finer around it (1/32-bit budgets, slab boundaries moved by single 128-row blocks,
      half-step K levels inside slabs), priced by headsim. Write after the search starts.
- [ ] Blocked / later: sub-1 K and K0 (needs the salted 0-bit read); fused-GEMM K ties (after the time table);
      radiance #328 check at the 1.15 port.
```

## BACKLOG:270-277 — 11-05 mining review leftovers (stale)

```text
- [ ] **From the 11-05 mining review** (`local/mine/review-2026-11-05-ideas.md`, triaged 11-06; ideas 1 and 8 are
  #102 / #103): idea 2 layer-split replicates (noise floor from half-mixes, no new quants; build the tool, validate
  against the measured seed pairs before trusting it); idea 4 writers' asym as a fixed-code refit (compare with w37's
  requant path); idea 10 0.8B 3-layer-proxy transfer coefficient (4070, ~1 h); ideas 5 / 6 narrow decode planes,
  fused sibling launches without K ties (→ `docs/design/archive/kernel-opts.md`; idea 5 may make i4 K2–3 worth building
  without A4); idea 7 per-block A8 exceptions for A4 (feed #46-03); idea 9 0.8B stream-policy testbed (before the
  27B search); ideas 3 / 12 head-only refit and last-quarter 27B healing (healing-class: ladder phase); ideas 11, 13,
  14 low priority.
```

## BACKLOG:283-291 — embedding-specific QAD (stale: embedding is bf16 in host RAM)

```text
- [ ] **Embedding-specific QAD / healing** (user question 2026-11-06; 0.8B first, after the hidden-state test):
  (a) **true QAT on the embedding only:** rows are independent lookups with no input Hessian, so after each update
  only the touched rows are re-encoded (trellis per row) — latent-weight training with re-quantization is feasible
  here, unlike the trunk; (b) per-row importance from the gradient at the embedding output (diagonal Fisher per
  token row, from a 0.8B backward pass; no new 27B Σdy² collection) for importance-weighted re-encoding; (c) rows
  of tokens absent from the training data get no signal: keep them at the static quant (#32: rare rows matter, so
  never let them drift), and make the data broad (#101's xcorp); (d) split each row's error into direction vs scale
  (layer 0 starts with RMSNorm, but the raw embedding also rides the residual stream) and test scale-only healing vs
  direction re-encode. Rule written before data.
```

## BACKLOG:347-348 — per-head K (low; #96 side result)

```text
- [ ] **Per-head K on ssm_qkv / attn_qg** (#96 side result: the Σdy²-weighted spread sits between GDN heads; ceiling
  ≈ 0.04 bpw overall). Needs a K per 128-row slab in the format and kernels: only with other per-slab work.
```

## BACKLOG:349-368 — volunteer compute v0 / rad-quant@home (stale: shelved)

```text
- [ ] **Volunteer compute v0 (parked, user 2026-11-05)** (moved to its own repo `/workspace/rad-quant-at-home` on 2026-11-06, history kept; w13 + w13b; tentative name **rad-quant@home**
  for display, **`radquant`** in identifiers: images, packages, CLI, hosts; points maybe "lumens"): queue server (stdlib Python,
  container, 61/61 noop e2e tests, restart / crash / partial-upload safe), worker image spec (ROCm, gfx1201), job
  types quant_layer / quant_head / eval_mix. Resumes when the V3 settings are frozen and the ladder starts. Two uses: ladder quant jobs
  and search evals (`eval_mix`, ~50–100 card-hours a stream pass; public slices only, the private-text share of
  accept / reject stays on our cards; needs local mix assembly from cached levels, not per-candidate downloads; 16 GB
  cards only for the lower sizes). Open:
  Docker Hub namespace; build the worker image and run one real job on an R9700 before publishing; where the
  server's volumes live on the queue host; admin = one read-only status endpoint. Donors (user, 2026-11-05): many R9700s (= our card:
  every search size fits; results not bit-identical across GPUs, so w13's tolerance check applies; cheap spot checks),
  hosts mostly ≥ 32 GB RAM: workers already declare RAM (`--ram-gb`); add a minimum per job type (trunk layer ~24 GB, LM head ~48 GB: its ~22 GB
  peak is tight on a 32 GB desktop). With a handful of R9700 donors ladder + search ≈ 2 days: start during the freeze.
  **Big-box tier** (4x R9700, 128 GB VRAM / 192 GB RAM builds in the community): 27B bf16 reference goldens (public data;
  first candidate, on the critical path), full-model backward passes (Σdy² collections on public data, REAL-Q's Fisher),
  fuller H_out accumulators, long-context checks, later healing / QAD and MoE. Trusted donors only (long jobs are not
  cheaply spot-checked: split-half and per-layer comparisons against our snapshots); never the user's traces; a box
  registers as one multi-GPU worker for these and as single-card workers otherwise.
  **Multi-card worker (v1):** one worker with N GPU slots (per-card processes, one shared cache and RAM budget), gang
  jobs claim all cards after a drain, with a server-side reservation so they do not starve; servers get a
  "cards needed" field per job type. Until then: one container per card.
```

## BACKLOG:393-396 — saturation at 0.5-2 bpw (stale: sub-1 sizes retired)

```text
- [ ] **Saturation at 0.5–2 bpw** (user, 11-03): the check above had only 13 mixes below 1.6 bpw (the r9 low-bpw mix
  files live on gpubox), and kfit2 + saturation fitted C ≈ 1.8, i.e. it would bite once whole-model KLD nears ~0.5
  (≲ 1.75 bpw, and V3.5's sub-1 K). Redo with the gpubox mix files, plus 6–10 new measurements at 0.5–1.5 bpw (V3.5 menu).: does c(1 − exp(−Σb)), b = −log(1 − ΔKL/c), predict measured mix
  KL better than ΣΔKL (ladder levels, V2 mixes, kfit2 swaps), esp. at 1.75–2.5 bpw? If yes, re-price the low V3 sizes.
```

## BACKLOG:419-434 — proxy negatives to reconsider at 27B (stale / done)

```text
## Proxy negatives to reconsider at 27B (scale-dependent mechanisms)

A 0.8B / 2B negative is final only if nothing about the idea depends on scale. Reconsider at 27B (or 9B) when the
mechanism is one of: activation outliers / massive activations (grow with model size: A8 / int8-activation and
rotation choices), depth (64 vs 24 layers: error propagation, sequential / output-aware quantization, healing),
matrix size (5120 × 17408: estimation noise, dead units, VQ / lattice gains), the untied 27B head (0.8B is tied), or
the near-lossless regime (0.8B at K3 has KL ~0.09, like the 27B near 2.0–2.25 bpw: high-bpw-only effects are
under-tested). Add a row when a proxy test fails for a reason on this list.

| proxy negative | scale mechanism | 27B check |
|---|---|---|
| #88 activation-denoising target (C1): K3 +3%, K2 +10% with level-matched noise | depth (64 layers: upstream error grows), error propagation | only if #87 / #88-02 show a depth trend |
| #33-22 more H_out windows past 1,024 do not help (0.8B) | matrix size (5120 × 17408 diagonals are estimated from the same windows: noisier at 27B) | the 27B collection's own 512 / 1,024 snapshots (split-half agreement) |
| #78-03 i8c gives nothing on top of H_out (0.8B K3) | matrix size / near-lossless regime (codebook-shape gains vs error-weighting overlap may differ) | the i8c 27B check with an H_out arm |
- [ ] **o_proj / GDN out_proj head-permutation act order (from #103, 11-06):** their 128-block trace spread (p90/p10
  2.83 / 2.58) is higher than down_proj's, where block act order gave −0.8%; CPU proxy first (`experiments/103-down-proj-act-order/`).
```

## BACKLOG:435-445 — rad-quant-at-home for big MoE; corpora; HF-pinned sources (stale)

```text
- [ ] **rad-quant-at-home for big MoE models (user 11-06; V4 era, after V3):** donors with TP2 / TP4 + MoE expert
  streaming generate (1) bf16 golden logits (forward only; verify by KLD vs a verifier's recompute of sampled docs),
  (2) input Hessians (additive over documents: split by doc shard × layer group; upload size is the limit — per-expert
  Hessians of a ~100B MoE are ~0.2+ TB per full set; accumulate many docs per donor, bf16 / compressed storage),
  (3) YAQA output-side Hessians only as diagonals / sketches (full Kronecker factors need backward passes and huge
  uploads; and H_out's gain shrank from 0.8B to 27B, so price it first). Targets: Qwen Flash-Next, GLM Flash 5.3,
  DeepSeek V4.1 Flash.
- [ ] **Larger / broader calibration corpora for larger models (user 11-06):** for future models, not V3.
- [ ] **rad-quant-at-home pulls source data (bf16 shards, published Hessians) from HF, pinned by revision hash
  (user 11-06):** no upload load on our hosts; donors and auditors can check inputs against HF. Our own derived inputs
  (e.g. H_out Hessians if adopted) need an HF dataset of ours (outward-facing: user approves).
```

## BACKLOG:465-468 — trained 2^15 LDS codebook (not pursued, user 11-07)

```text
- **Trained 2^15 LDS codebook (user 11-07: not pursued).** A 32 KiB int8 table in shared memory instead of the computed
  mul1 code. Estimated decode cost (unmeasured): ~0 to −5% at K5+, −5 to −10% at K4, −10 to −30% at K2–3 (random LDS
  reads with bank conflicts, the per-workgroup table fill, occupancy), for an uncertain gain of a few percent (QTIP's
  HYB). Not worth it at the low bpw where it would cost most. Reopen only with a V4 code redesign (see #113's bound).
```

## BACKLOG:724-730 — FFN corrector dropped (user + lead 11-14); trellis embedding on mad (stale)

```text
- Considered and dropped (user + lead 11-14): a trainable dense FFN corrector between the last layer and the head.
  LoRA (esp. on the last layers' FFN) + scales + block-wise cover what it could fix, it can't recover information lost
  upstream, and it is an architecture change (new radiance block, board acceptance unclear). Revisit only if the
  combination screen leaves a large systematic final-hidden-state error.
- [ ] **V4: trellis embedding on the mad codebook (user 11-14).** V3 ships the embedding on mul1i8 / mul1 (w144 donors,
  no new kernel). For V4: mad embedding donors + embed_exl3i mad decode (w150's byte-sum / madh), one codebook across
  trunk, head and embedding; check KL vs mul1i8 at equal K (proxy: mul1i8 ~0.8% better at L16) and gather speed.
```

## BACKLOG:739-760 — pooled allocation model + anomaly finder + reranker + probes (stale; gated on #192)

```text
### Pooled allocation model + anomaly finder (user 11-15) — GATED on #192's consensus result
Start only if the #192 consensus candidates match or beat the incumbents (stage 2 / t183), i.e. the cross-size pooling
structure holds. Then one research worker (Opus high, CPU on colo), both parts, outputs as #192 inbox files:
1. **Curve model of the allocation.** Per tensor K_t(size) = size + offset_t + slope_t·(size − 4) (~670 params for the
   ladder; allow a kink below ~2.5, since w165's joint fit hurt b1), fitted directly to every measured eval across sizes
   and slices (~1,400 rows, stratified statistic, slice offsets), so each size's evals inform the others. Optimize the
   curve under each size's byte budget → one candidate per size + in-between sizes.
2. **Anomaly finder.** Treat the search history as an experiment log: regress each candidate's paired outcome on its
   per-tensor deviation from the consensus curve (lasso / grouped by ~70 type × depth-band groups, pooled across sizes)
   → measured marginal value per group. Flag groups where it disagrees with the curve / fit.py, or changes sharply with
   size (kinks). #186's early-FFN starvation is the kind of case it should catch. Each flag → an inbox test at fixed
   size (shift bits toward / away from the group), judged by the normal rule + confirmation.
Caveat: thin data for 336 tensors; expect a few reliable group-level flags, not a per-tensor map.
3. **Learn-to-rank reranker (user 11-15).** w165's arm d was an XGBRegressor (reg:squarederror on whole-slice log r,
   early-stopped rows dropped), judged on ranking ρ; never a ranking objective. Try XGBRanker (rank:pairwise / ndcg)
   with groups = (size, slice, incumbent), labels = paired outcomes incl. early-stopped candidates (weaker labels) and
   stage-2 confirmations; same features + deviation from the consensus curve. Judged in w165's RULES-187 time-ordered
   replay against the current fit. Expect most value in a fresh search (V3.1 after QAD), little near the optimum.
4. **Uncertainty-targeted probes (user 11-15).** Bootstrap the consensus / curve model over its source models (and
   slices) → a per-tensor K band. Tensors with wide bands, or whose consensus K disagrees confidently with fit.py's
   sensitivity-optimal K, get ± inbox probes at fixed size. (fit.py is the sensitivity model and its posterior already
   drives the thompson moves; this adds the allocation-side view.)
```

## BACKLOG:809-814 — more trainable parameters for QAD (code-changing healing negative; learned A8 clip downgraded)

```text
- **More trainable parameters for QAD (lead 11-21):** (1) **code-changing healing** (PV-tuning style: KL-trained shadow weights →
  Hessian-weighted Viterbi re-encode per tile with the w210 batched encoder, a few rounds; same format, zero runtime cost; the lever for
  weight-side gaps such as 4.0); (2) [downgraded 11-21: #26 found clipping hurts A8 (per-row clip 0.9 +119 %), g32 vs g128 only ~2 %; absmax is near-optimal] **learned A8 clip ratios** (LSQ / OmniQuant style, per tensor or channel group, trained with arm
  Q's fake-quant; ~one multiply in the activation quantizer; targets the 5.5 A8 floor that KL-IQR buys back with 1.8× prefill);
  (3) per-output bias vectors (learned end to end; small format addition). Ruled out: norms, head scales, adapters (bits cost more than
  they save), finer scales / tables (V4 format).
```

## TODO:378-378 — repo plan: rxq merged into rad-exl3-mix; rename to rad-KTQ at release (stale: naming deferred, AGENTS.md "Names")

```text
**Repo plan (user 11-07):** rxq merged into rad-exl3-mix `tools/pipeline/` (history kept; old `/workspace/rad-exl3-quantizer` has MOVED.md, delete when happy). At the EXL3-V3 release rename the GitHub repo rad-exl3-mix → **rad-KTQ** (GitHub redirects old URLs; update the HF cards, paper, rqah's RXM references, update-git.sh; add a radiance pin file (fork URL, branch qc-exl3-v3, commit per release; plugins stay only in radiance-hero, user 11-07); the KTQ name still waits on the courtesy note to turboderp).
```

## TODO:464-472 — freeze checklist (11-05): KTQ name, separate model-agnostic quantizer repo decision (11-06, user + Code 000)

```text
- [ ] Freeze checklist (user, 2026-11-05):
      - **Name: KTQ — Knapsack Trellis Quantisation** (tentative; V3 = the first KTQ release; "EXL3-V1/V2" keep their
        names; credit turboderp / exllamav3 and Cornell RelaxML QTIP / YAQA). Collision-checked: no quantization method
        named KTQ (TRIM is a 2025 pruning paper, MTQ is NVIDIA ModelOpt's module). Courtesy note to turboderp first.
      - Separate, model-agnostic quantizer repo (patched exllamav3 core as a proper fork, driver, H_out / swj / writers /
        healing, knapsack), privacy pass; rad-exl3-mix stays the research record.
        Decided 2026-11-06 (user + Code 000): a side repo, not in radiance: encoder, library QAD, search, mix QAD in
        one Python pipeline; radiance gets only the runtime + eval primitives (plugin, KLD modes, mix assembly). Maybe
        later: a radiance mix-builder for custom sizes from a published ladder.
```

## TODO:525-525 — low-rank error capture (I10), never run

```text
- [ ] **Low-rank error capture** (I10): fraction of tr(dW H dW^T) in the top 16/32/64 directions, ~10 tensors.
```

## TODO:714-717 — deferred V3.5 list (I9, I12, I13, F9 never run)

```text
Fractional head curve and the K3.5 head (C4.5); 1/8 steps (U4); 7.0 / 8.0 releases with the new embedding and head,
t6.25-t8 (U3); sub-1 K and t0.25-0.75; decode variant, W4A8-style decode, 4-D frontier (U1, U5); hidden-state error
profile (I9); layer-cache evals (I12); SwiGLU epilogue fusion (I13); sequential Hessians (F9); re-ranker (C4.4,
dropped); further mining until after the release (C4.8).
```

## TODO:760-764 — Qwen Flash (MoE): iu4 on cold experts chosen per importance (10-30)

```text
- [ ] **Qwen Flash (MoE) next** (user, 2026-10-30): same ideas on its experts. iu4 on experts, chosen per expert by
      importance (routing frequency, output-Hessian mass): W4A4 for cold/robust experts, 8-bit for hot or sensitive
      ones. Note that in prefill each expert sees only its routed tokens (smaller M), so it is closer to
      bandwidth-bound than a dense linear. Bytes matter as much as TOPS there, so measure grouped-GEMM speed at
      realistic tokens per expert.
```

## TODO:800-813 — rad-exl3-mix GitHub publish checklist (10-30, unverified what was done)

```text
- [ ] **rad-exl3-mix GitHub publish** (repo `/workspace/rad-exl3-mix`; done: licence/NOTICE, no secrets outside
      `local/`, DM quotes removed, private-trace tools and handoff notes moved to `local/`, public `docs/ROADMAP.md`;
      this working TODO lives in `local/`). Before the first push:
  4. [ ] README results: V2 table per size (bpw, KLD, top-1, vs turboderp EXL3 / IQR-V3 / unsloth) from the **ver2
         final** (+ board scores if V2 gets scored), convergence plot.
  5. [ ] The released containers' `.mix` files and recipes (one per released size; not the stream's mixes).
  6. [ ] Curated optimizer data: measured mixes + KLD (results.jsonl), proxy tables, final fit report. No `.f32`
         scores, no Hessians.
  7. [ ] `docs/METHOD.md` (1–2 pages): pipeline, data discipline (pools, public only for the final pick), key
         lessons from EXPERIMENTS.md.
  8. [ ] How to run: requirements (ROCm, exllamav3 venv, radiance 1.13.0 + PR #292 plugins, challenge dataset) and
         the commands from quantizing to a finished mix.
  - [ ] **History:** earlier local commits still contain the removed text (DM quotes, trace tools, handoff notes):
        squash or filter the history before the first push.
```

## TODO:829-833 — second HF repo with checkpoints; own tooling repo; component release idea

```text
- [ ] HF: second repo for our models with checkpoints (mixes, before/after QAD).
- [ ] Release our tooling as its own repo (ourq, hproxy, radmix, kfit2/DP, auto pipeline, pools, EXPERIMENTS.md).
      EXL3 part frozen 2026-10-30 in `/workspace/archive/frozen-exl3-2026-10-30/` (`recreate/` = rebuild the K1–8 and ladder
      models; paths still iceman's). Release it separately from the new format's tooling.
- [ ] Component release idea: the deduplicated per-tensor pieces + an assembler that builds any custom .rad.
```

## TODO:905-935 — submission notes: how a category leader is chosen (leaderboard help text, 10-30); facts worth not re-deriving

```text
## Submission notes

- Scoring (Deadcode, 2026-10-30): each category is an efficiency score between KLD and size. Winning a category
  outright isn't required; **our goal is the frontier**, and the categories are secondary.
- Tier edges: unknown whether a boundary bpw counts as above or below. For finals, solve both sides (e.g. 4.99 and
  5.01) as a last knapsack step.
- **How a category leader is chosen** (leaderboard help text, 2026-10-30):
  - **The reference:** each scored entry is measured against the **unsloth frontier** at its own size. That frontier
    is the UD quants that no smaller UD quant beats, joined by straight lines on a log scale, and extended along the
    nearest piece beyond the smallest / largest.
  - **Score** = the entry's error / the frontier's error at the same size. For KLD it's the KLD itself; for top-1
    it's the miss rate (1 − top-1). 0.50× = half unsloth's error at that size.
  - **Who can lead:** only entries on the Pareto front. An entry beaten by one no larger leads nothing (sizes within
    0.25% count as equal). The lowest score leads, the smaller entry on a tie; submissions and references alike.
  - "Best in class" = the leader is under 1.00×. "Reference to beat" = no entry is, so an unsloth quant leads.
- **What this means for finalization:**
  - Optimize the *ratio* to the unsloth line, not raw KLD. A category's best entry can sit anywhere inside it; the
    upper edge is no advantage.
  - Before finals, fetch the unsloth UD quants' sizes and KLD / top-1 from the leaderboard, build the frontier
    (log-linear pieces), and pick per category the point of our frontier with the lowest ratio, for both KLD and the
    top-1 miss rate.
  - Stay on our own Pareto front: don't submit two entries where the smaller one is better.
  - Sizes within 0.25% count as equal, so a few-MB size squeeze at an edge buys nothing against a near-equal entry.

## Facts worth not re-deriving

- Real bpw = file bytes × 8 / 26,895,998,464 (embedding + head included); head or embedding: +1 bit ≈ +0.047 bpw.
- Leaderboard tiers (real bpw): Nano <3, Tiny 3–4, Small 4–5.5, Medium 5.5–7.5, Large 7.5–9.5.
- Paired SE on ~100k-position slices ≈ 1.5%; selection on calib only, public held out.
- Ladder embedding widths (3/4/5/6-bit Lloyd) were hand-picked on a 102k-position public-corpus subset (pre-pools).
- No error build-up with context length; T2 prefill is byte-identical on a 64k-token document.
```

## TODO:1123-1123 — A-16 soft / lookahead LDLQ and A-8 (user 11-09)

```text
- (user 11-09) A-16 soft/lookahead LDLQ: not for V3 (×N quant time for ~1%); at most a V4 low-bpw note. A-8 g_scale in the two-sided metric: dropped (the in-job scale refit and healing already cover a global scale).
```
