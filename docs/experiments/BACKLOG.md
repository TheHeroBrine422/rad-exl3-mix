# Backlog (DRAFT, w251, 2026-12-02): untested ideas only

Draft of `BACKLOG.md` for the user's review; the original is untouched. **Only ideas not yet tested.** Done work is in `INDEX.md` /
`LOG.md`; EXL3-V4 candidates live in `docs/design/v4.md` (B1–B18) and appear here as one-line pointers; tested-negative, superseded and
stale entries are one line each in *Closed* at the bottom; removed text with no INDEX / LOG record is in `ARCHIVE-todo-backlog-2026-12.md`.
Entry = title · source (file:line of the old BACKLOG unless said; date) · what · status. Candidates marked **[V4 cand. Nn]** are the w251
sweep's proposals (`rad-local/workers/out/w251.md` §1A); they are not in v4.md yet (the lead decides).

## Format & codebooks
- **Other rotations / outlier channels** [V4 cand. N1] · ROADMAP:167, old BACKLOG:40 (SpinQuant-type learned rotations, Atom-style outlier
  channels at A8); ParoQuant's rotation instead of the 128-point Hadamard. Screen on a few tensors with the K_eff / Hessian-proxy tools
  first. Status: open. Related tested: #47, #41, #103, #106.
- **Per-tile salt plane (best-of-4 salts per tile) and i8c at every level** [V4 cand. N2] · w116 final review, user 11-12 (dropped for V3 on
  runtime cost only; TODO:1150). Est. −1…−1.5 % (P≈0.4, encoder ×3.4, side plane, prefill +1–2 %) and −0.5…−1 % (P≈0.35, prefill +2–5 %);
  one CPU test (w87 held-out two-sided proxy, K2.5 / K4, ~1 day) decides both. Status: open (partly tested: #78-03 / -04 i8c null on H_out).
- **NTRY as a per-tensor knapsack option** [V4 cand. N4] · TODO:1136 (user 11-11), #136-01, #141-03. Sub-1 only so far: NTRY 16 0.946 / 0.981 /
  0.992, NTRY 4 keeps 59 / 75 / 96 % at ~¼ cost. Status: partly tested; K ≥ 2 untested.
- **Soft / lookahead LDLQ** [V4 cand. N3] · TODO:1123 (user 11-09, "A-16"; ×N quant time for ~1 %, "at most a V4 low-bpw note"). Status: open.
- **Ternary + local healing as knapsack options** [V4 cand. N11] · old BACKLOG:731-737 (user 11-14). Per tensor / block: ternary codes (~1.6 b + scales),
  heal locally against the bf16 block output, priced like any option; fair baseline trellis K1.5-1.75 + swj at equal bytes; gate 1 = ~6 tensors,
  offline. Status: open (no INDEX row).
- **Per-output bias (and boundary diagonal affine) field** [V4 cand. N12] · old BACKLOG:194, 415, 813 (F2 "boundary diagonal affine repair",
  closed form, 0.8B ~2 h); `v3/e3/settle/w91/exl3i-fields.md`. β = (W − Ŵ)μ per linear: 0.8B K3 −1.1 % (3 / 3 seeds, #120-03), +0.005 bpw,
  an add per linear unless fused; never on the 27B. Status: open; belongs next to v4.md §C phase 1 arms.
- **Faraway F4: exact last-layer output Hessian** · old BACKLOG:415. Status: open, low.
- **Low-rank error capture (I10)** · old TODO 11-01 ("fraction of tr(dW H dW^T) in the top 16 / 32 / 64 directions, ~10 tensors"). Status: open, low;
  IQR2 reports the low-rank shortcut as 1.2–1.5× params for 1 %.
- **Deferred V3.5 list, never tested:** hidden-state error profile (I9), layer-cache evals (I12), SwiGLU epilogue fusion (I13), sequential
  (quantized-prefix) Hessians beyond the writers (F9; cf. v4 B8). Source: old TODO "Deferred (V3.5 or later)", ROADMAP:196-197. Status: open, low.
- **Head tile layout split for fractional K** · old BACKLOG:694-698 (w137, #175 leftover): first 128 B aligned + fractional bits in a side stream;
  head GEMV 576 → ~629 GB/s at K4.125 ≈ 0.3 % e2e decode, only if heads go fractional. Status: open, low.
- **LittleBit-2, sub-1-bit low-rank binary** · old BACKLOG:774-789 (arXiv 2603.00042v2, CC BY-NC-ND, read-only; user 11-19). Step 1: per-tensor
  spectral-tail analysis on 27B / DS41 expert data with existing Hessians. Status: open, low (V4 targets ≥ 2 bpw; DS4.1-F K ≤ 2 experts).
- **Disaggregated quantization (DQ, arXiv 2609.26333)** · ROADMAP:124. Shared-weight form is what V3 does; separate prefill weights = serving
  variant. Status: open, low.
- → v4.md B6 (GF2 codebook), B11 (wider trellis; **correction: decode is free for mad at L ≤ 24, cost is encoder time**, see w251 §1B), B18
  (codebook by K; add madpop4 / w4a4 frontier).

- **FITQ comparison (Morrowmake, 12-01; github.com/Morrowmake/fitq, spec CC BY 4.0, C99 decoder Apache-2.0; converter not released).**
  Same direction as our mad + A8 (computed LUT-free code, Hadamard + int8 activations, int8 MMA). Differences worth testing:
  (1) **V = 4 per step**: one 32-bit multiply-hash yields 4 packed uint8 weights (t2–t3: 3 instr / 4 weights), vs mad's one hash per
  weight — matters for the tile decode of the A8 prefill / 17..128-row verify GEMMs, not for batch-1 decode (mad folds into sudot4);
  (2) **L = 32** state windows (encoder must be approximate: "effort" beam); (3) **split trellis for 3.5–6 bits** = coarse trellis +
  uncoded fine bit planes (= our B19 salt plane); (4) fractional 2.5 via step width kS = 10. Tests: K_eff of t2–t6 with our CPU
  screen (CPTC method) vs mad at equal bits; tile-decode cost in the exl3i A8 / slab kernels. Their −15.8 % KL vs EXL3 claim is vs
  turboderp's fp16 EXL3 (5.26 ops / weight), unverified, and their quantizer is unreleased. No AMD kernels exist yet.

- → v4.md **B29** (moved 12-04). **Intra-tensor bit allocation (user 12-04): per-slab K instead of a uniform fractional mask.** Today K3.25 = the same 16-step mask
  (e.g. 0x8888) in every tile. Ideas: (1) choose per 128-row slab (or tile) which get the extra bit; (2) wider spreads (K2 / K5 slabs) for
  rare important slabs. Prior data = #246 w04-blockgain **D6** (0.8B, CPU): across-128-row-block ceiling ½log₂(AM/GM) of predicted block
  costs is small overall (L-weighted 0.069 bit) but large on **GDN in_proj_qkv 0.19 bit** and **attn q_proj 0.125 bit** (z 0.056, MLP ≤ 0.03);
  a sorted K3 / K2 block split vs uniform K2.5 is +9 % proxy overall (splitting costs more than it gains) but 0.84× on qkv, 0.96× on
  q_proj; restricted to those two families −3.8 % proxy vs uniform. The D6 GPU KL arms (d6u / d6s / d6r) were never run. Cheapest test:
  run them (0.8B), then the 27B ceiling via predict.py on qkv / q_proj. Format cost: per-slab K (+ per-slab suh) and kernel dispatch by
  slab K (the head already does row slabs, R16). Related, not the same: B7 permutations (zero-byte reorder) could group important
  channels into the same slabs before a split. Input-side (column-block) allocation not measured.

## Quantizer & calibration
- **RLVR QAT (user 12-04, low confidence).** RL with verifiable rewards on the quantized model to recover benchmark scores. Concerns: it
  optimizes away from the bf16 model (our product is fidelity, judged by KL); NVIDIA's QAD report found task-loss QAT breaks RL-trained
  models while KL distillation preserves them; rollouts are expensive; student-written data already measured weaker than teacher text
  (#216). Only as a separate "tuned" variant, after QAD is exhausted.

  → **Tested #254 (w260):** V = 4 below mad and lc1 at K2 / K3 at any L; K1 at par only at L24 (beam, 27× encode). Open: a K1-only V = 4 code
  in the exl3i kernels if K1 tensors' decode cost matters (GPU bench needed); FITQ's −15.8 % claim stays unverified.
- **Statistics collection for a new model** [V4 cand. N10] · old BACKLOG:573-585, 381-388 (user 11-08). One combined H_in + Σdy² run, two-card
  pipelined micro-batches (~1.5–1.7×), real `causal_conv1d`, stop Σdy² at convergence; est. ~10–12 h for a dense 27B on two cards vs ~24 h.
  (Correction 12-04: V3 uses H_out at every level, #33-28 / #115; this line was stale.) Default stays H_in only (H_out gained ~−3 % at 27B). Status: open; sets the tier-2 price in v4.
- **Vision-tower calibration (image-token activations)** [V4 cand. N6] · old BACKLOG:642-645 (user 11-12). #182 measured vision KLD ×1.0 / ×1.3 / ×1.6
  (K2.5 / K4 / K6) and found nothing singling out the text-only Hessians. Status: partly tested; low.
- **Embedding-specific "true QAT" etc.** → see Closed (embedding is bf16 in host RAM).
- → v4.md B1 (mixed Hessians + xgap; prior #101), B2 (row-scale polish; note #138 / #196-U), B3, B8 (error feedback), B9 (asymmetric writers;
  **27B tested: #105, #165-D0**), B7 (permutation; #117 adopted, #106 dropped).

## Allocation & search
- **Uncertainty-targeted probes** · old BACKLOG:757-760 (user 11-15). Bootstrap the consensus / curve model → per-tensor K band; ± probes at
  fixed size where the band is wide. Status: open, low (V4 search).
- **QAD-aware search (V3.2 question)** · old BACKLOG:493-496. Re-price sensitivities after healing; weight QAD lr by M1 sensitivity. Inputs from the
  V3.1 finals (per-tensor scale-gradient norms, per-group healing gains). Status: open.
- → v4.md B10 (1/8-bit steps; #224 says 0.16 %; real-requant menu test TODO:86; add decode price of finer K, TODO:1264), B15 (gradient
  sensitivity; baseline to beat = #169 H_out prior β 0).

## QAD
- **QAD cost ladder / library QAD** [V4 cand. N9] · old BACKLOG:451-455, 292-306 (user + lead 11-07, 11-06). (1) mix-independent closed-form fits
  (library, donor-computable), (2) per-level healing, (3) per-mix end-to-end; push as much as possible into (1)–(2) so QAD amortises over sizes.
  0.8B checks: additivity of healed pieces. Status: open, low-med.
- **DFlash2-tap matching** · old BACKLOG:485-488 (user 11-13): hidden-state MSE at the five tap layers only; judged on KL and drafter acceptance.
  Status: open, low (QAD only).
- **QAD schedule leftovers** · qad-ideas B4 (calib-anneal cooldown, xcorp constant phase), B9 (1−√ cooldown), A10 (rounding-divergence diagnostic),
  A5 (tied scales, retest at 0.5M / 3e-4), A16 (Sophia-type diagonal step), B6 (prompt-side rows 0.1–0.3×), B8 (self-generated responses), E3 (per-row
  loss cap), F4 (2.25 and other sizes). Status: open, all low; V3.1 is the last QAD on the 27B.
- **Hybrid block-wise → trellis re-encode against learned targets, merged low-rank correction** · old BACKLOG:514-561 (user 11-08). Covered by v4.md §C
  phase 2 / phase 1; block-wise local-MSE stages are dead on the 27B (qad-ideas D1-D3). Status: → v4.md §C.
- → v4.md §C (QAD-ready fields; #215 value-remap null, #165 L8 worse), unfreeze-then-requant (old BACKLOG:123-131, 497-512).

- → v4.md **B31** (cost-model side, moved 12-04). **QAD gain vs saturation (user 12-03).** At low bpw the search's additive cost model (sum of per-tensor KL) over-predicts and a
  saturating fit is more accurate; QAD also helps most at low bpw (V3.1 / V3: 2.00 0.77 → 4.00 0.96). Hypothesis: saturation = the
  tensors' errors interact (not independent), and that interaction is what joint QAD training can heal but per-tensor search can't.
  Predictions: (a) the gap (additive prediction − measured KL) predicts QAD gain; (b) after QAD the model is more additive (less
  saturation); (c) for B21 (search ⇄ QAD) the cost model must be refit after each QAD round and plans priced on the post-QAD response.
  Confound: across our 5 sizes both just track bpw. Tests: (1) 27B, CPU, lead: saturation per size from kfit residuals vs the V3.1
  ratios, and re-fit kfit on V3.1 tensors (straighter?); (2) 0.8B: equal-bpw mixes with spread vs concentrated damage (different
  saturation), QAD each, correlate gain with the saturation gap (w250-style setup). Also the output-side split: QAD gain on confident
  vs uncertain teacher positions from existing V3 / V3.1 `.rows` (top-1 stats).

- **Free-then-requant follow-ups (12-04, after #253 / w265):** (a) pick which tensors to free by gradient sensitivity /
  Newton-decrement score with greedy re-scoring and a stop rule (crossarea #259 XV-B1) instead of family order; (b) the re-encode
  Hessian: student-forward (now) vs refreshed after QAD vs teacher; (c) transfer check on the 27B with the MLP-down family only before
  any recipe adoption; (d) a search refit after QAD (B21) — w265's re-encode-K arm is its smallest version; (e) MXFP4-STE → HEPH /
  EXL3 was no better than bf16 free-then-requant on single tensors (#240 P4–P6, untuned recipe); revisit only for MXFP4-native sources.

## MoE
- **Grouped-GEMM speed at small M per expert** · old BACKLOG:69 (and TODO 10-30). In prefill each expert sees only its routed tokens, so it is
  closer to bandwidth-bound than a dense linear; measure at realistic tokens per expert. Status: open (w208 has an expert bench).
- **W4A4 for cold / robust experts, 8-bit for hot ones** · TODO 10-30 (user), w208 madpop4 / mad4. Status: open → pairs with v4 B17 / B18 (R3).
- → v4.md B17 (per-expert allocation; add **NatScale**, arXiv 2610.20353: per-expert gradient sensitivity, contrast-calibrated, LP, old
  BACKLOG:456-463).

## Kernels & speed
Candidates for v4 §1 "one combined set of kernels" [V4 cand. N8]; status open for all unless noted.
- **Decode at batch 4–8** · old BACKLOG:765-770 (user 11-19, BetterBench): the int8-mad path flips compute-bound (371 tok/s at conc 8, ×2.7 from conc 1;
  MXFP4→FP8 ~600). Kernel work, Opus / Fable-tier.
- **Decode kernels after radiance 1.17** · old BACKLOG:216-220: block-per-tile GEMV with K-split waves + biased-int fold; barrier-free 16-token tile;
  gated act-quant in the gate_up epilogue. Related list in `design/kernel-opts.md`.
- **Activation quantize fused into the rotation (prep) pass** · old BACKLOG:68.
- **saber-engine read for V3's kernels** · old BACKLOG:330-342 (user 11-05): FP4 prefill GEMM decode-in-tile, decode GEMV variants, fused norm + quantize.
  Not yet in `kernel-opts.md`.
- **Kernel autoresearch on other radiance kernels** · old BACKLOG:322-329 (libr4d attention, GDN scan, i8a8 tiles, D-LSA kernels); needs the
  autoresearch-v3 kernel task.
- **Small-output exl3i kernel for ssm_ab** (~0.4 ms / step) and **ssm_out producer** (+8 % gemm_us) and **GEMV epilogue / prologue fusions**:
  TODO draft "Later".
- **Autoresearch on KV quantization** · old BACKLOG:231-254 (user 11-06; parked; radiance #416 once merged). Other: **D-LSA runtime option /
  residency** (ROADMAP:131-145).

## Tools & pipeline
- **User-side mix builder / user-built sizes** · old BACKLOG:255-262, 799-803 (user 11-06 "interesting", 11-20 "meh"). Publish the store +
  sensitivity model + a small solver; download one manifest. → v4.md §1 tools (thinly provisioned tensor menu).
- **Mining with the local Qwen** · old BACKLOG:659-660; AGENTS.md "Now" 4. Status: open (user wants to restart).
- **Session archive as training contexts** · old BACKLOG:470-482 (user 11-07): pi-sessions rendered into Qwen's template, bf16 Qwen regenerates the
  assistant turns (spec-decode draft data, QAD for real-use releases); never for selection. Status: open.
- **Claude-work quality audit** · old BACKLOG:926-959 (user 11-28) → v4.md [AUD]; pass 1 running (INDEX #231).
- **Native quantizer optimisation pass; exl3r4d / exl3i kernel merge; upstream path** → TODO draft "Now" / "Blocked".

## Data, corpus & evaluation
- **RULER-style long-context probes for quants** [V4 cand. N7] · old BACKLOG:315-321. Harness built (`eval/ruler/`, w66; 0.8B / 27B probe runs),
  no V3 release check logged. Status: open (use of an existing tool).
- **Drafter acceptance as a release metric / quantized drafter** [V4 cand. N5] · old BACKLOG:263-269, 369-372, 761-763. EXL3-mad drafter vs MXFP4
  (needs the DFlash2 block to accept exl3i linears); acceptance length on held-out text. Status: open.
- **Corpus and eval design lessons** [V4 cand. N13] · old BACKLOG:590-596 (user 11-12): ship the bf16 noise floor with the goldens, score
  model-written rows only, Horvitz-Thompson expert sampling with raw dumps, pools sized per use, whole long traces for eval only.
- **Calib-like tools / agentic corpus** · old BACKLOG:343-346: our gains are largest on calib's agentic text (H_out −19 %, stack −35 % at K3) and
  least on xcorp's tools / agentic text. Status: partly addressed by xgap (#217); → v4 shared corpus.
- **Public references** [V4 cand. R1] · old BACKLOG:598-639: DS4.1-F teacher logits (brandonmusic, MIT) and the TrellisMX benchmark protocol; for the 27B
  `phaedawg/...distribution-fidelity-768x2048-v1` (KL table incl. NVFP4 and other quants), whittle-distill (top-20 logprobs, licence check),
  Distill-1M (no logprobs). All held-out / eval use or optional QAD data, ledger-recorded.
- **Intelligence vs KLD for QAT / MXFP4 sources** · old BACKLOG:900-924 (user 11-28) → v4.md §2 / §3b.
- **Serving-noise floor on the 27B** → TODO draft "Later".

## Other models
- **DeepSeek-V4.1-Flash-1017:** engram tables (quantize like an embedding, SSD-resident), thin per-expert Hessians (needs a larger corpus), HEPH on
  MXFP4 experts (→ v4.md §3b), TrellisMX comparison; old BACKLOG:446-450, 610-627, 892-899. Plan phases in TODO draft "Blocked".
- **hy4flash and Qwen Flash-Next / GLM Flash 5.3 quants:** future-model default is H_in only (user 11-08); reason to quantize hy4flash: current
  quants can likely be improved (old BACKLOG:986-989).
- **Unattributed paragraph kept verbatim** (old BACKLOG:588): "But what I will add to my lists of things to try is seeing if a lower quality
  but lower overhead int4/int8 quant can be viable. But that will need to be post very heavy trellis kernel optimization to confirm it's as good
  as it's gonna get." Status: open (user idea; cf. madpop4 / w4a4, v4 B18).
- **iceman data / storage cleanup** · old BACKLOG:984. Status: open (user).

## Closed (tested negative, superseded or stale; one line each)
- Plan to the V3 stream (uncertainty-aware solve, partial pooling, reranker retry, stop rule, D3) · old BACKLOG:5-32 · done / negative: #187, #20, #183, #203.
- A4 g128 / clip, A4 by depth, W4A4 test, iu4 kernel, trellis on the int4 grid · old BACKLOG:40-43, 60, 67, 133-139 · negative: #46, #46-03 (A4 stays out).
- Per-tensor clip ratios (A8) · old BACKLOG:44 · negative: #26 (clipping hurts A8).
- Quarter / continuous / row-by-row K · old BACKLOG:47-50 · done / negative: #36, #224 (0.16 %), #29-02, #96.
- K0 (drop a tensor / low-rank) · old BACKLOG:56-57 · stale (K0 dropped 11-01).
- Best-of-N rotation seeds · old BACKLOG:142 · negative: #41 (spread 0.5 %).
- Vocab-tiered head / embedding; trellis embedding vs Lloyd · old BACKLOG:106-107 · negative / done: #32, #35, #174.
- 3D knapsack, frontier display, speed model · old BACKLOG:97-103 · superseded (int8-only): #176-02.
- Head as slab-plan curve, refine head locally, low-budget slab heads · old BACKLOG:148-153, 568-570 · superseded: #155-#157 (uniform R16 head).
- Embedding Fisher at h0, embedding-specific QAD, trellis embedding on mad · old BACKLOG:283-291, 562-567, 728-730 · negative / stale: #119, embedding = bf16 host RAM (#174, LOG 11-13 decision).
- 27B confirmation queue rows (H_out, estimator, tile CD, gen mask, scale refits, healing, A1) · old BACKLOG:166-194 · done / dropped: #33-28, #33-29, #77, #153, #83, #85, #104, #112, #165, #81-04.
- Sibling-sequential asym writers · old BACKLOG:190, 673-686 · negative on 27B: #105 (1.0067), #111, #165-D0 (c 0.983 [0.964, 1.005]).
- Self-calibration on own sessions · old BACKLOG:207-215 · negative: #91.
- V3 prefill as IQR, f16 two-pass at 6+ bpw · old BACKLOG:198-206 · done / stale: #184, v4 B5 dropped.
- Act order inside the trellis; bf16 (row, 128) scales · old BACKLOG:221-225 · negative: #95, #102, #110 (block act order for residual readers adopted: #117).
- Σdy² as knapsack price · old BACKLOG:399 · negative as a prior: #169 (β 0).
- Faraway A1, E10 · old BACKLOG:404-414 · dropped / null: #81-04, E10.
- Hidden-state / intermediate-layer loss, block-wise QAD, MSE family · old BACKLOG:307-314, 491-492, 655-658, 861-882 · negative: qad-ideas D1-D3 (MF25-2M 0.853, MW25-2M 0.851, MJ25-2M 0.852 vs plain ~0.85).
- A8 in the QAD loop, QAD combination screen, move reranker · old BACKLOG:489-490, 716-727, 705-714, 752-756 · done / negative: qad-ideas C3, #191, #187.
- Trained 2^15 LDS codebook; trainable FFN corrector between last layer and head · old BACKLOG:465-468, 724-727 · not pursued (user 11-07 / 11-14): text in the archive file.
- Trainable codebook tables as a healing knob; table-QAD on packed CPTC · old BACKLOG:791-797, 852 · negative: #215 (value-remap ≤ 0.5 %, within noise).
- Code-changing healing (PV-tuning style), low-rank projected / second-order QAD steps, per-document gradient normalisation · old BACKLOG:809-814, 853-857 · dead: w218, #225, w234, qad-ideas A2 / A7 / A8 / A14.
- More swj fit tokens · old BACKLOG:688-692 · negative: #150 (stays 1M).
- Re-time the hash codebook; QTIP fine-tuning check · old BACKLOG:662-686 · done: #177 (mad everywhere).
- Mixed H_out; collector two-sequence pipeline (for 27B) · old BACKLOG:374-388 · stale: #115 block-diagonal H_out adopted; collector speed kept only under "Statistics collection".
- Saturation at 0.5–2 bpw · old BACKLOG:393-396 · stale (sub-1 sizes retired, TODO 11-14).
- Per-head K on ssm_qkv / attn_qg · old BACKLOG:347-348 · negative / low: ≤ 0.04 bpw (#96).
- Volunteer compute (rad-quant@home) · old BACKLOG:349-368, 435-445 · stale: shelved; donors = lent boxes (AGENTS.md).
- Pooled allocation model + anomaly finder; learn-to-rank reranker · old BACKLOG:739-756 · stale (search closed with #203; reranker #187 null).
- Proxy negatives to reconsider at 27B · old BACKLOG:419-432 · stale / done (#88, #33-22, #78-03).
- Mining-review leftovers (11-05) · old BACKLOG:270-277 · stale (consumed; kernel ideas in `design/kernel-opts.md`).
- Learned A8 clip ratios · old BACKLOG:811 · downgraded: #26.
