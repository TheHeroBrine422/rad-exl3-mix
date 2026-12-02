# w16 · w15's review applied to `exl3-v2v3.tex` (2026-11-05, CST)

Backup of the input: `exl3-v2v3.tex.pre-w16`. I checked every fix against its source myself: the board JSON plus
`eqsize.py` (rerun), LOG / INDEX, `v2.md` / `v3.md`, `H27.md`, `v3/e3/a4/README.md`, `collect.py`, `data/*`,
`eval/pools/*`. LOG line numbers in w15's review are ~65 lines off now (new entries at the top); the entries are the same.
Build: `./createpaper.sh` → 9 pages (as before), no overfull boxes. `figs.py` changed: (a) board label "EXL3 reference
(SC)"; (b) tail heat map y axis 0-based so block numbers match the LOG and the caption; (c) A1 inputs renamed
`a1-colo/thor.jsonl` → `a1-cpu1/cpu2.jsonl` (the 11-05 machine-name rename broke the build; the rename was content-identical).
Table 2 was moved earlier in the source (`[tp]`) to keep 9 pages; it now sits on page 6, just before §7.

| # | outcome |
|---|---|
| 1 | fixed: the abstract leads with IQR-V4 at equal size (6–18% higher KL at 2.5–5, IQR-V4 1–3% smaller at equal KL, level at 5.5, 14–36% lower from 6); IQR-V3 dropped from the abstract (user decision 1) |
| 2 | fixed: reference = turboderp's SC set everywhere (abstract 10–28%, recomputed; Table 1 header and caption; Fig. 1 legend and caption; equal-size text). The plain set is mentioned once: it is no better at equal size, except 6 bpw by ~3% (recomputed). The review's 10.2–31.1% comes from `v2/hf/README.md`, not the board JSON |
| 3 | fixed: "6–18% above IQR-V4 at equal size from 2.5 to 5, level at 5.5, 14–36% below from 6 (26–36% at 7–8)" (recomputed) |
| 4 | fixed: "presumably because" in the Fig. 1 caption and Results |
| 5 | fixed: "unsloth's GGUFs need 15–20% more bits than V2 … (23–48% above 6)" |
| 6 | fixed: V2 method adds "(in-sample: ~0.85× on a held-out Hessian half; equal in real KL at K6)"; abstract says "in-sample proxy error" |
| 7 | fixed: "mixes with a bf16 head broke, KL 17, through a plugin bug found and fixed later; not re-tested since" |
| 8 | fixed: 0.19 (plain additive 0.28) vs 0.11–0.13, in the text and in Table 2 |
| 9 | fixed: an early K1/K2 misfit was fixed by targeted swaps; the final fit still under-predicts K1-dominated swaps by 20% (36% CV), so V3's model gives K1 its own factor |
| 10 | fixed: "verify slice not used in V2's search (shares 30 / 73 documents with two earlier comparison slices)"; appendix row too |
| 11 | fixed: "edge over the reference ladder … (2 documents; the ratio is flat per position bin)" |
| 12 | fixed: "3.5, 5.5–7.0, 8.0 and 9.0" |
| 13 | fixed: "most claims use 2–6 seeds (single-seed results are marked)". Marked single-seed: the YAQA factorial, the attribution, C9, the healing structural results; "512 is 2% worse at K3, level at K2"; §6 header reworded |
| 14 | fixed: "bit-identical to the reference kernel on CUDA after fixes" (no HIP rerun logged) |
| 15 | fixed: "documents capped at 2,048 tokens, each run whole and unbatched"; appendix golden row "≤2K tokens" |
| 16 | fixed: MoE noise-floor sentence dropped (user decision) |
| 17 | fixed: "an estimated +17% / +60% (K6 confirmed in KL)" (LOG E1b entry: matches the paper bound) |
| 18 | fixed: "~116 in the per-shape timings (an earlier microbenchmark gave 130–137)" |
| 19 | fixed: the 25–30% claim is removed; the only speed number left is the design doc's "~14% lower `gemm_us`" for A4 on all of gate_up + down, labelled as a design estimate (user decision 3) |
| 20 | fixed: the A4 paragraph is rewritten to the current decision: all-MLP test #46-02 failed at K2 (×1.14 / ×1.16 vs ≤ 1.10); A4 becomes a per-tensor knapsack option on i4 weights for the fast variant at ≤ 3 bpw, its kernel only if the knapsack predicts a clear gain; third variant only if ≥ 15% faster. Pass-rule row: "failed at K2". New rows: the #46-03 rule (appendix) and the #46-02 negative (Table 2). The int4-grid ladder sentence is kept (the i4 codebook ladder stands in `v3.md`) |
| 21 | fixed: "medians 0.99–1.01×, every tensor within 0.95–1.04" |
| 22 | fixed: abstract "fractional rates in 1/8 steps (any K = a/b in principle)"; "qtf2, 1/8 steps" |
| 23 | fixed: "cross-entropy at tokens sampled from the model's own distribution, i.e. the Fisher", in the text and the appendix (`collect.py` samples labels via multinomial) |
| 24 | fixed: "K3 −8.8%, K2 −6.3% over 3 seeds" |
| 25 | fixed: "1,920 sequences (1,350 distinct windows; the rest repeat windows with fresh labels), ~20 h" (36.6 s × 1,920 = 19.5 h); appendix H_out and compute rows too (H27 amendment 2) |
| 26 | fixed: 4–25× (the plotted 1,536 snapshot peaks at 25.5×) |
| 27 | fixed: the unsupported per-sequence sentence is dropped (LOG: the collector doesn't log per-sequence energy) |
| 28 | fixed: caption "Blocks 6 and 9 dominate layers 0–18, block 11 is high in layers 25–33, layers 35–63 are flat (≤1.5×)", recomputed from the figure data (block 11 leads from layer 25 at 2.2×; the review said 27). Figure axis made 0-based to match. Text "layers 39–63 flat" → 35–63 |
| 29 | fixed: swj on the plain base 0.969 / 0.914 added; C9 labelled "on the plain base, single seed" |
| 30 | fixed: ρ = 0 numbers: ≈0.81 / 0.75 vs the plain base (0.857 × 0.945, 0.824 × 0.916), ≈0.845 / 0.78 on top of H_out (LOG #87-05); K4 / K5 0.868 / 0.888 labelled "measured at ρ = 0.5" |
| 31 | fixed: "K3 0.886–0.891"; "Tails improve too (checked on the stack without swj; KL99.9 gains less than the mean)" |
| 32 | fixed: "(inconclusive by its rule)" |
| 33 | fixed, differently from the suggestion: I kept 6ND ≈ 7×10^17 and stated its assumption (student forward, recompute, input gradients, no weight gradients; teacher logits stored; an online teacher adds a third). That matches the source estimate (`docs/ideas/2026-11-02/heal.md`: 3 forward-equivalents, teacher from the golden) and keeps the 1.5–3 h figure consistent with it |
| 34 | fixed: caption "ends level (K2) or slightly lower (K3); on the scoring golden 0.995–0.997" (checked against `curves.txt`) |
| 35 | fixed: CD and A1 marked "(27B CPU proxy)", A1 "KL not yet measured" |
| 36 | fixed: i8c "adopted (11-02) on its −1.7 to −2.7% alone; it then added nothing on top of H_out (6 seeds), so it is likely dropped" (user decision 4) |
| 37 | fixed: "≈0.02 bpw for one extra GEMM (up only; 0.03 with gate)" (0.865 → 0.105 bit × 23% ≈ 0.024) |
| 38 | fixed: "split-precision fp32 emulation (0.8B) 10× better than bf16 but fails its rule" |
| 39 | fixed: "(27B)" on diagonal output scales and the upstream rule, "(27B CPU)" on residual-stream rotation |
| 40 | fixed: "per-128 groups 5× better, still +0.009 (gate_up) / +0.006 (down) per family" (LOG E1b table) |
| 41 | fixed: "short of its 0.97 bar" |
| 42 | fixed: each number names its variant (30K@3 + rest@1: 0.0140 vs 0.0081; rest@2: +40% over bf16 on multilingual) |
| 43 | fixed: "replacing it with gradient-weighted or denoised estimates, or quantised-upstream ones for all tensors, lost; the largest gains add output-side or sibling information to it" |
| 44 | fixed: "radiance 1.16.0 port (built; the swap test runs on it, plugin parity tests pending)" (TODO: GPU tests and parity still listed as next) |
| 45 | fixed: derivation stated ("roughly half the 0.8B stack gain and the knapsack gain of the V3 option menu, −21% / −10% / −10% / −6% predicted with the V2 model"). I could not reproduce the four percentages exactly from that rule (3 bpw comes out ~21–22%, not 23%), so they stay as "~" estimates |
| 46 | fixed: "Prefill in the fast variant: an estimated 4.0–4.3 ms per layer, 8–16% above FP8 (not yet measured)" |
| 47 | fixed, with more than the review asked: pools-v3 counts are qad 2,799 / verify 856, and the amendment moved **0.97M tokens and two ~250K-token traces** (`amend-2026-11-01.json`: docs 2300 and 4723, the qad pool's long-agentic traces). So the paper now says qad 4.77M with 2 long traces, verify 3.15M with 4. V2's pre-move counts are given under the table (the V2 section's pool sizes stay pre-move, which is correct for V2). **`AGENTS.md`'s pool table still shows verify with 2 traces (rich, express) and qad with 4, and pools-v3's `traces` field was copied unchanged; the lead should check this against the corpus** |
| 48 | fixed: the pass-rule row is the amended K2.5 rule (dy / bn / seed control, 1,920 snapshot, bn-vs-dy choice, "running") |
| 49 | fixed: "consecutive qad-pool windows … from each document's start" |
| 50 | n/a (privacy OK). Rechecked after the edits: no machine names, paths, IPs or emails in the .tex; the `figs.py` input names are now neutral too |
| 51 | fixed: the sentence is dropped (see 16) |

Also from this session (user list): the V3 sizes now include 7.0 (fast + accurate); research points are 1.5 / 1.75, then
0.1 bpw steps below 1.5; the third (A4) variant only at ≤ 3 bpw if ≥ 15% faster; the Σdy² collection stopped at 1,920
(items 25 / 48; status: "stopped at 1,920 sequences"; the swap test is marked running).
Extra (not in the review): Table 1's first row paired V2 1.98 with SC-2.00 at 2.12 bpw, but the nearest SC entry is
SC-1.80 at 1.94 bpw (0.2584). Fixed, and the caption now says "nearest size, where one lies within 0.17 bpw", which
describes every row as printed.
