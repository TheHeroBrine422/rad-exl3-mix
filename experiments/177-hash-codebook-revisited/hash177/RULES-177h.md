# #177 head bench rules: hash-codebook variants as R16 head donors, real head-only KL (w139, 2026-11-13 ~11:25 AM CST)

Written before any hash head donor exists. Committed alone before the first job. Lead notes 11-13 11:05 / 11:10 / 11:20 /
11:35 AM CST (`notes/w139.md`): the head is the hash study's test bench; this file replaces the colo proxy table as the
deciding evidence for codebook variants (the proxy, stage 2, stays a screen). It changes nothing in RULES-177.md
(trunk levels), which waits for this bench's winners (lead: trunk only after a 2-family transfer check, own amendment).

## Donors (ds8, own tree `/data/q27/w139h/code`)

- Tree = w119's donor tree on ds8 (`/data/q27/heads/w119/code`, = repo ourq.py) + `experiments/177-hash-codebook-revisited/hash177/ourq-hash.patch`
  (`--codebook hash`) + `experiments/177-hash-codebook-revisited/hash177/exl3hashm/` (exl3hash, w48, plus an optional 256-entry output map). Same SRC
  (`w119/exl3`), same inputs (R16.npy, hd-R16 H_out, template, bf16 checkpoint) and **w122's exact flags**: `--only-head
  --save-wq --head-perm R16.npy --qtf2 --frac-ext SRC --scaled-hessian --sigma-reg 0.025 --codebook C --hout hd-R16
  --hout-blocks group --sigma-reg-out 0.03`, f16 activations. Only the codebook changes.
- **Gate (before any hash donor is scored):** `--codebook i8` K4 on the patched tree must give tensors byte-identical to
  w122's `q/R16s003/K4` (`q-head.safetensors` and `wq/lm_head.safetensors`, every tensor; metadata aside) and a fit-gen
  KL vector equal to `R16s003-K4.npz`'s. Fail: stop, no hash data is read.
- **Arms at L16** (exllamav3's GPU trellis is 16-bit; L17 / L18 have no GPU quantizer, see below), value = q · 4 k_inv
  (mul1i8's int8 grid and step), S = bytesum(((s · A + B) mod 2³²) & 0x3F3F3F3F), A 0xd0474b, B 0x2545F491:
  - **I** (control): w122's mul1i8 donors `R16s003/K{2.5,4,6}` (existing, not rebuilt).
  - **H**: q = S − 126 (IQR's code with w27's A; = RULES-177's arm H).
  - **HG**: q = MAP[S], Gaussian quantiles of S's CDF, sd matched to H (`mkmap.py hg`; decode: a 256-entry int8 table).
  - **HC**: q = MAP[S], cubic shaping z + 0.02 z³, sd matched (`mkmap.py hc:0.02`; decode: 2 packed FMAs a pair).
  K = 2.5, 4, 6 each (9 donors). Stage-2 iid screen (L16, 512 tiles) for orientation, not a prediction: H ×1.009 /
  1.008 / 1.055, HG ×1.005 / 0.994 / 0.970, HC ×1.006 / 0.996 / 0.979 MSE vs mul1i8 at K2 / 4 / 6.

## Scoring

- score119.py (w119, unchanged) on w119's **fit-gen** dump (deciding) and **search-gen** dump (second slice), exact
  head-only KL of every gen row, `exl3:wq=…,perm=R16.npy`; ref.npz and the control arms' npz copied from w122's
  `scores/{fit,search}` (identical code, dump and reference; the gate checks one).
- **Statistic:** per (arm, K, slice) R = calib-weighted head-only KL(arm) / KL(I) (report119 `Set.ratio`: per-document
  calib-composition weights, 2,000-resample document bootstrap, seed 0, 95 % CI); unweighted ratio, top-1, rare-script
  and rare-token guard ratios (report119 `Set.guard`) reported beside it.
- **Equal-quality Δbpw:** the K at which the I curve (w122's 17 i8 donors on the same slice, KL log-linear in K between
  grid neighbours) reaches the arm's KL, minus the arm's K (negative = the arm saves bits).
- **Labels** (deciding slice; no automatic adoption: the user decides): "better" if the 95 % CI lies below 1 at a K,
  "costs" if above, "at par" if it contains 1. A K where fit-gen and search-gen point estimates differ in sign beyond ±1 %
  is "slice-dependent". Fast loop: an arm labelled "costs" at all three K is dropped from later variants.

## Later variants (each added here as a dated amendment before its donors exist)

L17 / L18 exact Viterbi (needs our own GPU trellis for L > 16), beam L20, tile CD on the head, per-K constants, libquant
TCQ cross-check, and the head's decode-step time (box2 e2e, R16 head packs, base vs hash builds). Trunk transfer
(ffn_down + attn_qg splice, real 27B KL) only for a winner here, as an amendment of RULES-177.md.

## Cost

9 donors × ~4 min on one ds8 card (locks: card + ram.lock shared, w122's), scoring ~10 s a donor. Runtime cost of what
it measures: decode −4 to −10 % (stage 1; HG / HC add a table / 2 FMAs a pair, to be timed); head-only rows, no ladder.

## Amendment 1 (2026-11-13 ~11:50 AM CST, after the K4 H / HG fit-gen rows; a sign fix, no change of meaning)

The Δbpw line above says "the K at which the I curve reaches the arm's KL, minus the arm's K (negative = the arm saves
bits)": the formula and its stated sign disagree (an arm with less KL than I at K has K_eq > K). The stated convention
stands: **Δbpw = K − K_eq, negative = the arm saves bits** (rep177h.py fixed to match). Nothing else changes.

## Amendment 2 (2026-11-13 ~11:55 AM CST, after the K2.5 / K4 rows of H, HG, HC; adds a noise floor, changes no label)

Seen: at K4 every arm is "at par" on fit-gen (×0.975–0.981) and "costs" on search-gen (×1.030–1.051), H K2.5 the
same (0.979 / 1.035): slice-dependent beyond ±1 % (the rule above). The document bootstrap does not contain the
quantization noise of one donor (a new codebook is a new draw of every row's error), so the head bench's resolution is
unknown. Added before any replicate exists:
- **Seed replicates** (ourq `--seed-offset 1` and `2`: new rotation seeds, everything else equal) of **i8 and H at K4 and
  K2.5** (8 donors; names `i8s1`, `i8s2`, `Hs1`, `Hs2`), scored like the others.
- **Readout (per K and set):** the seed floor = i8 s1 / s0 and s2 / s0 (calib-weighted ratios); the **3-seed ratio
  R3 = mean over seeds of KL(H) / mean over seeds of KL(i8)** with a bootstrap that resamples documents (2,000, seed 0).
  A codebook difference is called **resolved** only if R3's 95 % CI excludes 1 on both fit-gen and search-gen in the same
  direction; otherwise "within noise" (the single-seed labels above stay as reported, with this caveat).
- HG / HC at K2.5 are dropped from the queue (their K4 rows differ from H's by ≤ 0.6 %, far inside the spread seen);
  HG / HC / H at K6 stay (the screen puts HG / HC's gain over H at K6).

## Amendment 3 (2026-11-13 ~4:25 PM CST, lead note 1:55 PM CST; before any full-size libquant donor exists)

**IQR-V4-form head donors through radiance libquant** (`beam/iqh.py` via `abqg` gptqsim on one ds8 card; only an 8,192-row
timing run exists, never scored): upstream q38-27b-iq*r-v4's head line — `tcq=L tcq_rows=256 block=1x* scale=f32
transform=fwht128 tcq_gain=G damp=0.01 tcq_order=1`, calib = the published lm_head input Hessian — at **K2 (L15, G 1.04)
and K4 (L16, G 1.12)**, two codes through the same path: **Q-mad** (`tcq_code=mad`, IQR's code) and **Q-i8** (`tcq_lut` =
mul1i8's 2^L values). 4 donors, ~5–6 h each on one card (4 cards in parallel).
- Scoring: as above (score119.py, fit-gen deciding / search-gen, calib-weighted), perm id.
- **Readouts:** (a) Q-mad / Q-i8 at K2 and K4 (the code, libquant's encoder held fixed); (b) Q-i8 K4 / w122's i8 K4 donor
  and Q-mad K4 / w122's (IQR-V4's quantiser vs ours at equal K, same code: encoder + scales + rotation differ).
- **Labels:** single donors per arm, so amendment 2's seed floor applies: a difference is called **resolved** only if
  the calib-weighted CI excludes 1 on both slices in the same direction **and** the point estimates lie outside
  ±4.5 % (the largest seed-floor spread seen); otherwise "within noise".
- Not run on the head (reported from the proxies instead): L17–L20 exact / beam / seeded-refine donors — our LDLQ has no
  GPU trellis above L16, and the proxies put the whole L20 gain at 1–3 % MSE (≤ 0.02 bpw), below this bench's floor.
