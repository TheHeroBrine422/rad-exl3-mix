# w15 · Accuracy review of `exl3-v2v3.tex` (2026-11-05, CST)

Read-only check of `local/paper/exl3-v2v3.tex` (built PDF is in sync: tex 22:43:01, PDF and all `fig/pdf/*` 22:43:02–04
on 11-04), its figure inputs (`figs.py` data files, read and recomputed in python; figures not rebuilt), and the
sources: `docs/experiments/LOG.md` / `INDEX.md`, `search/lb/results-2026-11-04.json` + `search/lb/eqsize.py` (rerun),
`docs/design/v2.md` / `v3.md`, `docs/research/iqr-v4.md` / `moe-kld.md`, `v2/hf/README.md`, `local/TODO.md`,
`proxy2b/exp/*/README.md`, `v3/yaqa/H27.md`, `v3/yaqa/collect.py`, `data/*`. Line numbers are the .tex's; sources
are `file:line` (LOG = `docs/experiments/LOG.md`). "Recomputed" means I computed it from the source file. Equal-size
comparisons use eqsize.py's rule: log-KL linear in bpw between a series' neighbouring entries.

Severity: **error** = wrong or unsupported · **imprecise** = rounding, missing caveat, superseded wording · **nit**.

## Findings

### Abstract, V2 results, board

1. **L31 (abstract)** "level with IQR-V3 from 2.5 to 4.5 bpw and below it from 5.5 bpw up". True against IQR-V3
   (`v2/hf/README.md:20-21`, scored 11-01). But the body (L140, Table 1, Fig. 1) compares with **IQR-V4** (on the
   board since 11-04), which is below V2 at 2.5–5 bpw. So the abstract leaves out the current main competitor and
   reads more favourably than the body. **imprecise (important)**. Fix: add e.g. "IQR-V4 (11-04) is 6–15% lower in
   KL than V2 at 2.5–5 bpw (0.05–0.12 bpw at equal KL); V2 leads from ~6 bpw."
2. **L31 vs L135 vs Table 1 / Fig. 1: "reference EXL3 ladder" means different things.** The abstract's "10–31% below
   at equal size" uses the better of turboderp's SC and plain containers (`v2/hf/README.md:61-80`; recomputed
   10.2–31.1%). Table 1's "ref. EXL3" column, Fig. 1's "EXL3 reference ladder" (`figs.py`: names starting `EXL3-SC`)
   and L135's "2–9% smaller" (eqsize `exl3v2 vs EXL3-SC`: 1.7–8.8%) use SC only. Against SC only, V2's KL is 10–28%
   lower; against SC+plain, V2 is 2.2–10.8% smaller. **imprecise**. Fix: define the ladder once (SC+plain envelope,
   say) and use it in all four places, or label each.
3. **L140** "EXL3-V2 trails IQR-V4 by 7–13% at 2.5–5 bpw". Source `docs/research/iqr-v4.md:9-17` compares nearest
   (not equal) sizes, gives V4 relative to V2 (−7…−13%), skips 3.0 and 4.0, and at 5.0 sets V2 5.00 against the
   larger V4 5.07. Recomputed at equal size: V2/V4 = 1.125 (2.49), 1.104 (3.00), 1.182 (3.49), 1.101 (3.99), 1.111
   (4.50), 1.062 (5.00). So V2 is **6–18% higher**, i.e. V4 is 6–15% lower. "Level at 5.5": 1.033 ✓. "By 35–50% at
   7–8": V4/V2 at equal size is 1.48 (7.0), 1.55 (7.3), 1.36 (8.0), i.e. V2 26–36% lower. **imprecise**. Fix: "V2's
   KL is 6–18% above IQR-V4's at equal size from 2.5 to 5 bpw, level at 5.5, 26–36% below at 7–8."
4. **L109 (Fig. 1 caption)** "where the f16 path keeps exact high-K values"; **L141** "where an int8 grid caps the
   other formats". Neither cause was tested. `iqr-v4.md:17` gives it only in parentheses. Our own int8-grid cost
   (×1.35 proxy error at K8, LOG:908) makes it plausible. **imprecise**. Fix: "presumably because …".
5. **L135** "15–20% smaller than unsloth's dynamic GGUFs from 2 to 5 bpw (23–48% above 6)". eqsize gives UD's size
   relative to V2: UD needs +15.2…+19.7% (2–5.1 bpw) and +23.0…+48.1% (above 6). Expressed as "V2 is X% smaller",
   that is 13–16.5% and 19–32%. The direction is inverted. (The other three eqsize statements on L135–138 use the
   right direction: V2 vs SC 1.7–8.8% smaller, V2 0.9–3.2% larger than IQR-V4, IQR-V4 +2.9…+15.2% from 6 bpw.)
   **imprecise**. Fix: "unsloth's GGUFs need 15–20% more bits than V2 for the same KL (23–48% above 6 bpw)".

### EXL3-V2 method

6. **L28, L71** "0.75–0.80× the proxy error of the reference EXL3 tensors … the first and largest V2 gain". The
   source is right (`docs/design/v2.md:63`), but the ratio is **in-sample**: quantised on, and scored on, the same
   published Hessian. On a held-out half-Hessian, #50 measured K4 0.775 in-sample vs 0.851 out of sample, and K6
   0.774 vs 0.852 (LOG:1018-1024; "~9% of the advantage is in-sample", with an expected smaller share at 10M tokens).
   On real KL, ours and turboderp's K6 are equal (+1.3%, z 1.26, LOG:1064). **imprecise**. Fix: add "(in-sample;
   ~0.85× on a held-out Hessian half; equal in real KL at K6)".
7. **L74** "a bf16 head broke the model, KL 17". `v2.md:18` and INDEX #66 say the same, but LOG:1195-1200 (10-31,
   #34) found the cause of the same symptom: the unquantised-head fallback in `qwen35_exl3` wrote bf16 output into
   the f32 logits buffer. It was a plugin bug, fixed in radiance-hero 9a156d0. The 10-30 "bf16 head breaks mixes"
   entry (LOG:1437-1440) most likely hit the same path. As written, it reads as a property of a bf16 head.
   **imprecise**. Fix: "a plugin bug (found and fixed later) broke mixes with a bf16 head; not re-tested since".
8. **L86 and Table 2 (L351)** "A symmetric global link … fitted worse (cross-validated log-RMSE 0.28 vs 0.11–0.13)".
   LOG:1669: "CV log-RMSE 0.28 (additive) -> 0.19 (link forms) -> 0.11–0.13 (directional)". The symmetric link
   scored **0.19**; 0.28 is the plain additive model. **error**. Fix: "0.19 (additive: 0.28) vs 0.11–0.13".
9. **L97** "The K1/K2 levels were under-predicted by 20–36% until targeted swaps fixed the fit". The 20–36% (LOG:1140,
   #44, 10-31) is the **final** V2 model's misfit on the three K1-dominated band swaps: 20% in-sample, 36% CV, K2
   only 5%. The same entry concludes that V3 needs its own K1 factor. `v2.md:64` says targeted swaps fixed "a
   misfit of K1/K2" but gives no number. So the number belongs to the misfit that remained, not the one that was
   fixed. **error**. Fix: drop the number, or "the final fit still under-predicts K1-heavy swaps by 20% (36% CV);
   V3 gives K1 its own factor".
10. **L102** "Finals were picked on an untouched verify slice (244 documents, 316K positions)". `v2.md:56` says
    "untouched". But the provenance check (#56, LOG:1048) lists ver2 sharing 30 docs with calB and 73 with calBbig.
    Both were read in V2-era comparisons (AGENTS.md, "Old slices"; e.g. #10 on calib-B, LOG:1732). **imprecise**.
    Fix: "a verify slice not used in V2's search (it shares 30 / 73 documents with the earlier calB / calBbig
    comparison slices)".
11. **L105** "showed V2's edge holding from 8K to 250K tokens". The edge is over turboderp's SC 4.00, and the result
    rests on **2 documents** (#52, LOG:1000-1004, "2 docs only"). **nit**. Fix: "(2 documents; the ratio to
    turboderp's ladder is flat per position bin)".
12. **L73** "(used at 3.5 and 5.5–9.0 bpw)". `v2.md:15-16` lists 3.5, 5.5, 6.0, 6.5, 7.0, 8.0 and 9.0; the 7.5 mix
    has none. **nit**. Fix: "3.5, 5.5–7.0, 8.0 and 9.0".

### Methodology

13. **L160** "every claim uses 2–6 seeds", and **L210** "2–3 seeds, every seed in the same direction unless noted".
    Several stated results are single-seed: the YAQA factorial (#33-10, L218-220; LOG:711-725, one quant per arm); the
    per-family scale factor C9 (L260; LOG:312 "Single seed each", plus a transfer check to seed 1); all healing
    structural results (headroom, depth, library, L278-286; `data/night1103/w06-heal.txt`, seed 0 only); the gain
    attribution (#82, L228); and K4 healing (marked "seed 0"). Some multi-seed results are mixed: "512 is 2% worse"
    (L227) holds at K3 only, while K2 is −0.7% (LOG:219). **error** (overstated as a general rule). Fix: "most
    claims; single-seed results are marked" and mark them.
14. **L157** "bit-identical on CUDA and HIP after fixes". On CUDA, qtf2 is bit-identical to the fork's kernel
    (LOG:822). The HIP identity-gate rerun after the CUDA fixes is planned (LOG:823) but no rerun is logged.
    **nit**. Fix: drop "and HIP", or log the rerun.
15. **L159** "whole documents unbatched"; **L441** "0.8B search golden … documents whole". g08-search1 caps documents
    at **2,048 tokens** (`proxy2b/exp/w10-longpos/README.md:3`, `proxy2b/YAQA08.md:159`). So every 0.8B KL ratio in
    the V3 sections comes from contexts of at most 2k tokens, while the private set is long (~35% of public scored
    positions are in long agentic traces, same README). **imprecise (important for transfer)**. Fix: "documents
    capped at 2,048 tokens, each run whole and unbatched".
16. **L165-168** "Hybrid MoE models behave very differently (discrete routing turns rounding differences into a floor
    two orders larger)". No repo source. LOG:133-136 compares our chunking floor (~0.0007) with "the 0.025 reported
    on Discord". That is **~35×** (1.5 orders), and the log attributes that floor to other causes ("mostly elsewhere
    (QSA / sparse attention, batching)"), not to routing. `moe-kld.md:28-29` gives Q6/Q8 floors of 0.003–0.019 for
    MoEs vs 0.0007 dense (4–27×), which still include quantisation error. **error** (unsupported cause and size;
    see also item 51). Fix: drop the sentence, or "a Discord report puts a serving floor near 0.025, ~35× ours; its
    cause is unknown".

### EXL3-V3 format and kernels

17. **L175-176** "rounding existing codes after the fact costs +17% at K5 and +60% at K6". These are the analytic
    ("on paper") bounds (LOG:1587-1588). At K6, the measured KL agreed with them (LOG:1339). **nit**. Fix: "costs an
    estimated +17% / +60% (K6 confirmed in KL)".
18. **L184** "our f16 path ~130–137" (TOPS). This dates from E2 (LOG:1526, `v3.md:35`). knap4's measured speed table
    (#45, LOG:1007) later gives f16 core ~116 TF ("not 135") and iu8 ~2.2× that. **imprecise** (superseded). Fix:
    "~116 (measured core)".
19. **L192** "With int4 on the MLP … ~25–30% faster again". The source estimate is "~14% lower `gemm_us`"
    (`docs/design/v3.md:50-51`). I found nothing that supports 25–30%. **error**. Fix: "an estimated ~14% lower
    `gemm_us`", or derive the new figure.
20. **L192-193** "at an estimated +8% KL at 2 bpw … a 0.8B test is queued"; **L467** pass-rule row "int4 MLP
    activations … --- queued". The test has run: #46-02 (d1106) at K2 gives **1.139 unhealed / 1.161 healed** (2
    seeds, z > 24) against the ≤ 1.10 rule. It **fails at K2** whatever K1.5 shows (LOG:26-27; INDEX #46-02).
    Knock-on: #90-02's rule builds the int4/int8 overlap ladder only if d1106 passes (`v3/e3/sub1/README.md:20-24`),
    and L194 and the V3 ladder sentence (L201-202) assume int4 MLP. **error** (superseded). Fix: report the K2
    failure (+14–16% on the 0.8B stack) and recheck the int4-ladder and fast-variant wording.
21. **L199** "the fractional rates sit on the integer error curve (0.98–1.04× the interpolation)". Medians are
    0.988–1.002 at K1.25–4.5 (LOG:1135; recomputed from `v3/e3/data/fracsweep.jsonl`) and 0.997–1.006 at K5.5–7.5
    (LOG:1179). Per tensor, the range is 0.947–1.020 (low K) and 0.980–1.042 (high K). The paper's "0.98–1.04" is
    neither the medians nor the full range. **imprecise**. Fix: "medians 0.99–1.01; every tensor within 0.95–1.04".
22. **L32, L197** "any rational rate K = a/b". The implementation covers 1/8 steps (qtf2; the fork's masks are 1/16).
    **nit**. Fix: "rates in 1/8 steps (in principle any a/b)".

### EXL3-V3 quantiser stack

23. **L225, L399** "Σ_t dy_t² (the output gradients of the KL to the model's own distribution …)". The collector
    computes cross-entropy at **labels sampled from the model's own distribution** (true Fisher, as YAQA;
    `v3/yaqa/collect.py:6, 450-453, 490`). The gradient of a KL to the model's own distribution would be zero at the
    model itself. **error** (technical description). Fix: "output gradients of the cross-entropy at tokens sampled
    from the model's own distribution (Fisher)".
24. **L226** "keeps the gain: K3 −8 to −9%, K2 −5 to −8% over 3 seeds". For Σdy² (`edy`), the 3-seed result is K3
    −8.8%, K2 −6.3% (LOG:425). Sketch B's diagonal over 3 seeds is −8.1% / −5.4% (LOG:532-536). The −8% at K2 is seed 0
    alone, which the log calls "lucky" (LOG:542). **imprecise**. Fix: "K3 −8.8%, K2 −6.3% (3 seeds)".
25. **L230** "one fp32 pass over 2,048 sequences … ~21 h"; **L398-399** "27B: 2,048". The collection stops at the
    **1,920** snapshot (`v3/yaqa/H27.md:34`, amendment 2; LOG:14-15). The qad pool has only 1,350 windows of 2,048
    tokens, so the sequences beyond 1,350 are repeated windows with fresh labels (`collect.py:43`; LOG:169). On the
    0.8B, repeats added nothing (#33-22, LOG:308). **imprecise**. Fix: "1,920 sequences (1,350 distinct windows),
    ~20 h".
26. **L234** "a few blocks carry 4–27× the median energy". The figure's data (`data/hconv/block-energy-gate.json`, 12
    blocks) peaks at 25.5× (layer 0, block 9). The 27× in LOG:101-102 comes from an earlier snapshot. **nit**. Fix:
    "4–26×", or name the snapshot.
27. **L235** "The per-sequence loss of those blocks is ordinary: the energy sits in specific positions." I found no
    source. LOG:106-107 says the outlier sequences are still to be identified and "collector does not log
    per-sequence energy yet". **error** (unsupported, unless there is an unlogged check). Fix: drop, or log the check.
28. **L246 (Fig. tail caption)** "Two blocks dominate layers 0–30". From the plotted data, blocks 6 and 9 are the top
    two only in layers 0–18 (4–25×). In layers 19–24 nothing exceeds 2.2×. In layers 25–33 a different block (11)
    leads at 2.2–4.3×, and layers 35–63 stay ≤ 1.5×. **imprecise**. Fix: "Blocks 6 and 9 dominate layers 0–18; block
    11 is high in 27–33; layers 35–63 are flat."
29. **L260** "A per-family global scale factor gains about as much alone (K3 0.973, K2 0.911)". That is C9 on the
    plain base, single seed plus a transfer check (LOG:312). swj's 0.970 / 0.912 are on H_out. The two pairs are not
    on the same base. **nit**. Fix: "(C9 on the plain base, single seed: 0.973 / 0.911; swj on the plain base was
    0.969 / 0.914)".
30. **L265-266** "Plain: K3 0.857, K2 0.824; on H_out: 0.880 / 0.845; at K4/K5 0.868 / 0.888". These are **ρ = 0.5**
    results: #87 ran at "λ 1, ρ 0.5" (LOG:314), and #87-02 / #87-04 ran before ρ 0 was adopted (LOG:208-214). The
    sentence just before says ρ = 0 is what ships. With ρ 0, LOG:210-212 gives plain ρ0/ρ0.5 0.945 / 0.916 and "net
    vs edy alone about 0.845 (K3) and 0.78 (K2)", i.e. plain ≈ 0.81 / 0.75 vs base. (Fig. 3's 0.755 / 0.704 are ρ 0
    ✓.) **error** (numbers do not match the stated setting). Fix: give the ρ 0 numbers, or label these "(ρ 0.5)".
31. **L290-291** "On the full stack: K3 0.886 …; Tail metrics improve with the mean". K3 is 0.886 / 0.891 over 2 seeds
    (LOG:131). The tail check (LOG:154-161) was on the edy + asym stack, seed 0, not the shipped stack, and KL99.9
    improves less than the mean (K2: 0.891 vs 0.665). **nit**. Fix: "K3 0.886–0.891"; "tails improve too (checked
    on the edy + asym stack)".
32. **L294** "A broader mix … is 1.4% worse on calib-like text". The measurement is right (1.0110–1.0163, every seed
    > 1; LOG:92-94), but by its own rule it is **inconclusive** (gray zone 1.01–1.03). The appendix (L465) says so;
    the body does not. **imprecise**. Fix: add "(inconclusive by its rule)".
33. **L296** "∼6·27B·4M tokens ≈ 7×10^17 FLOPs". The arithmetic is right (6.8e17 for 4.19M tokens). But 6ND fits
    training, not this setup: the teacher's online forward (+2ND) and checkpoint recompute (+2ND) are missing, and
    no weight-gradient GEMMs are needed (−2ND). That gives ≈ 8ND ≈ 9×10^17. **nit**. Fix: use ~8ND, or state the
    assumption.
34. **L303 (Fig. heal caption)** "one pass over twice as many fresh windows ends slightly lower". The held-out curves
    (`data/heal-curves/curves.txt`) end lower only at **K3** (0.0762 vs 0.0769). At K2 the single pass ends slightly
    **higher** (0.3066 vs 0.3056). On the search golden, the single pass is 0.995–0.997 at both K (LOG:90).
    **imprecise**. Fix: "ends level (K2) or slightly lower (K3); on the scoring golden 0.995–0.997".
35. **L210 vs L307-311** The section header says "Numbers in this section are the 0.8B proxy … KL ratios". Tile CD
    (−0.7%) and A1 (0.865 / 0.833) are **27B CPU trellis proxy errors**; the Fig. a1 caption does say so. A1's KL
    has not been measured (LOG:84; #81-04 running). **imprecise**. Fix: mark both "(27B CPU proxy error; KL not yet
    measured)".
36. **L309** i8c "so it is likely dropped". The user adopted it on 11-02 (LOG:348; `v3.md:177-180`; INDEX #78
    "adopted (user)"). Since the null on top of H_out (#78-04, LOG:217) no decision is logged, and #81-03 and #90
    run on i8c. Meanwhile the appendix (L395) lists plain mul1-i8 as the default codebook. **imprecise**. Fix:
    "adopted 11-02; no gain on top of H_out (6 seeds); the 27B check decides".
37. **L310** "≈0.03 bpw for one extra GEMM". The 0.03 bpw is the up+gate figure (0.833 → ~0.13 bit on down;
    LOG:83-84). The one-extra-GEMM variant is up-only (0.865 → ~0.10 bit → ~0.024 bpw). **nit**.

### Table 2 (negative results) and its summary

38. **L328** "bf16 backward for H_out collection (27B): … split-precision fp32 emulation 10× better than bf16 but not
    needed". The bf16 noise result is 27B (#33-03). The split-precision test was on the **0.8B** (#33-14 / #33-15),
    and it **failed its pass rule** (LOG:611-627, 569-590): it was not dropped as "not needed". **imprecise**. Fix:
    "split precision (0.8B): 10× better than bf16 but fails its 1e-3 rule; the collector stays fp32".
39. **Table 2 caption "0.8B proxy unless marked"**. Three rows measured on the 27B carry no mark: diagonal output
    scales (gate 2d, LOG:1103-1106), upstream's automatic output-scale rule (#48, LOG:946-951) and residual-stream
    rotation (27B CPU proxy, LOG:1325-1330). **imprecise**. Fix: add "(27B)".
40. **L344** "Int4 activations on every linear (27B, per row): +0.149 KL …; per-128 groups 5× better, still
    +0.023–0.025 per large family". The +0.023–0.025 figures are the **per-row** single-family costs (LOG:1402-1407).
    With g128, gate_up costs +0.009 and down +0.006 (LOG:1414, 1423). This also contradicts the paper's own L188
    (g64: ~0.008 / ~0.004). INDEX #26-02 has the same slip. **error**. Fix: "per-128 groups 5× better overall;
    per family +0.009 (gate_up) / +0.006 (down) at g128, still too much".
41. **L337** "K2 0.976 (every seed, under its 0.97 bar)". 0.976 is above, i.e. short of, the 0.97 bar (LOG:313 "bar
    0.97 missed"). **nit**. Fix: "short of its 0.97 bar".
42. **L347** "KL 0.0140 vs uniform 0.0081; +40% on multilingual text". Two different variants: 0.0140 is
    30k@3 + rest@1, and +40% is 30k@3 + rest@2 on the multilingual slice vs bf16 (LOG:1242). **nit**. Fix: name the
    variant for each number.
43. **L362-364** "every attempt to replace the calibration input Hessian … lost; every gain came from adding
    output-side or sibling information while keeping it". Three problems. The writer step **does** replace the
    writers' H_in with the Hessian of the sibling-quantised inputs (L263-264), and it wins. The gen-weighted H_in, a
    replacement, was inconclusive with K2 0.976 on every seed, so it did not clearly lose. And swj, healing, CD,
    i8c and damping add neither kind of information. **imprecise**. Fix: "replacing it with gradient-weighted or
    denoised estimates, or quantised-upstream ones for all tensors, lost; the largest gains add output-side or
    sibling information".

### Status and projection

44. **L369** "the radiance 1.16.0 port (all plugin tests pass)". `local/TODO.md:621-627` records the branch and builds
    only, with "Next: GPU tests of the plugins (needs a card: after #33-24), parity vs 1.15.1". The LOG has no pass
    for 1.16.0 (LOG:45 only says the swap test uses it). **error** (unsupported as of the log). Fix: "ported and
    built; GPU tests and parity after the swap test", or log the tests.
45. **L371-373** "EXL3-V3 lands ~33% below V2 … at 2 bpw, ~23% at 3, ~20% at 4 and ~12% at 5". The only source I
    found is `iqr-v4.md:22-23` ("−20…−33% vs V2 at 2–4 bpw, `local/TODO.md` estimate"). I found no per-size split
    and no 5-bpw value in TODO or the design docs. −33% at 2 bpw exceeds the whole 0.8B K2 stack (−30%), so it must
    also include knap4's V3-menu gain (2.0 −21%, 3.0 −10%, 4.0 −10%, 5.0 −6%; LOG:910). Half the 0.8B stack gain
    times that menu gain reproduces all four numbers. The bpw conversion is consistent: recomputed ~0.22 / 0.19 /
    0.17 / 0.11 bpw → 11 / 6 / 4 / 2%. **imprecise**. Fix: state the derivation ("knap4 V3 menu × half the 0.8B
    stack gain").
46. **L374** "Prefill near FP8 speed". The estimate is 4.0–4.3 ms vs FP8's 3.71 ms (+8–16%), and nothing is measured
    yet. **nit**. Fix: "within ~10–15% of FP8 (estimate)".

### Appendix

47. **L438-439** Data table: qad 2,810 and verify 845 are the pre-amendment `pools.json` counts. `pools-v3` (the only
    pool file to use, and the one the V3 runs use) has qad **2,799** and verify **856** (`/workspace/AGENTS.md:17-22`).
    The token counts are also pre-move (AGENTS.md: "Token counts before the move"). The note column says the 11 docs
    moved, but the numbers don't reflect it. **imprecise**. Fix: pools-v3 counts, with the token totals marked
    "before the move".
48. **L457** 27B swap-test pass rule. This is the original K3 rule. The amendment (`H27.md:19-34`, before data) makes
    it **K2.5** with arms bn / dy / s1, the noise floor n = |log(s1/base)| from seed offset 1, bn preferred unless dy
    is clearly better, and the collection stopped at 1,920. It now disagrees with L230 / L370. **imprecise**
    (superseded). Fix: the amended rule.
49. **L407-408** "windows of 2,048 tokens from each document's start; adopted: one pass over 2,048 windows (≤64 per
    document)". At up to 64 windows per document they are consecutive windows, not just each document's start
    (d1105 `--per-doc 64`). **nit**.

### Privacy

50. No IPs, machine paths, ssh/key names, tokens, emails or content from the user's traces in the .tex or PDF. Only the
    author handle and the GitHub URL appear. Machine names (iceman / Thor / colo) and hostnames are absent; only CPU
    and GPU models are named. The agent traces are mentioned only as a corpus (18.5M tokens, redacted, never
    published), which matches AGENTS.md. **OK**.
51. **L165-168** (see item 16). If the MoE-floor sentence comes from the Discord report ("the 0.025 reported on
    Discord", LOG:135; "Code's 0.025", INDEX #33-26), it repeats another person's unpublished statement. It is
    uncited and unattributed, so the risk is low, but for an outside reader it should be dropped or cited with
    permission. **imprecise (privacy, low)**.

## Checked and found correct

- **Table 1:** every KL and bpw (V2, IQR-V4, ref. EXL3 = SC) matches `results-2026-11-04.json` after rounding (the
  bpw column is bytes × 8 / 26,895,998,464).
- **Setting:** calib 10.26M / 4,789 and public 1.69M / 596; the bpw definition; 248,320 vocabulary and
  embedding + head ≈ 9.4% of parameters; 64 layers, 3:1 GDN, 4 KV heads × 256, 5,120 → 17,408; hardware (2× R9700
  32 GB, 30 GB host; 5975WX; 2× 8251C; 4070 12 GB; 0.8B shares the vocabulary).
- **V2 method** (`v2.md`): 16 sizes 1.5–9.0; ~8,100 proxy rows; ~1,200 fit measurements; knots every 8 layers;
  family factor 1.15–1.23 (LOG:1678); 1 MiB DP with nearest rounding; Lagrangian exact only on hull points; refit every
  ~6 measurements; ~1,450 evaluations of 1.5–5 min on 90–165K positions; flat past ~500 steps at 2.75–4.5;
  best-of-many fit-slice picks ~3% optimistic; 33 bf16 tensors at 9.0; pool token sizes (pre-move).
- **eqsize** (rerun): V2 1.7–8.8% smaller than SC (→ "2–9%"); V2 0.9–3.2% larger than IQR-V4 at 2.5–5.4 (→ "1–3%");
  IQR-V4 +2.9…+15.2% from 6 bpw (→ "3–15%"); IQR-V4's lead 0.05–0.12 bpw.
- **Speed:** V2 ~8.0–8.1 ms (9.0: 7.33); IQR 3.8–4.4 ms; FP8 3.71 ms (board); T2 two-pass 8.08 → 6.74 and
  4.33 → 3.65 ms, byte-identical (`docs/experiments/BACKLOG.md:192`, mined sessions); V3 estimate 4.0–4.3 ms
  (`iqr-v4.md:62`); MLP ≈ 67% of trunk FLOPs (`v3.md:50`).
- **Activations:** base 0.00101; A8 g128 +5e-5, g256–1024 +1.5–1.8e-4, per token +4.7e-4; A4 g64 gate_up ~0.008,
  down ~0.004; 337 × 32 proxy at ±30%; iu8 ~255 and iu4 ~490 TOPS.
- **Integer grids:** int8 searched ×1.000–1.004 at K1–6, ×1.024 at K7, ×1.347 at K8 (LOG:908); int4 ×1.01 / ×1.07
  (×1.007 / ×1.059 on the GPU). ±127 ≈ 3.5σ checks out: byte-sum σ 147.8 / 4 = 36.9, and 127 / 36.9 = 3.44.
- **Ladder:** 24 + 25 + 8 + 9 = 66 levels; ~180 card-hours at ~2.75 h a level (`v3.md:18-21`).
- **YAQA:** Sketch B +7% / +15% at 8K; factorial: gradient-weighted H_in +19.8%, calib H_in + H_out −9.9%; 27B gate
  2e +31 / +44%; gates 2b/2c +17…+30%; gen mask K3 0.979, K2 0.96; 512 vs 1,024 (+2.2% at K3); nothing past 1,024;
  short documents neutral; pisess +3.5% at K3; attribution 44 / 39 / 13 / 3%, holding at K4 / K5; ~10 MB
  accumulators; 36.6 s per sequence and 28.4 GiB per card.
- **Heavy tail and hconv:** layer-0 gate max/mean 6,366; gate layers 35–63 flat (≤ 1.5×) in the figure data. Fig.
  hconv plots exactly the "plain reference" section of `data/hconv/result-2026-11-04.txt` (plain 0.932 / 0.925 /
  0.922 / 0.945 / 0.940 / 0.936; bn 0.932 / 0.925 / 0.921 / 0.924 / 0.923 / 0.921, at 128–768 training sequences).
  1.6% better at 768 (0.9213 / 0.9364) and a plateau from 384 both hold.
- **Scale refits, writers and the stack:** swj 0.970 / 0.912 (3-seed means); ρ 0.5 and ρ −0.25 worse than ρ 0;
  sibling transfer 1.049 / 1.026. Fig. stack = the seed means of `data/d1104/stack-vs-base.txt` (0.907 / 0.880 /
  0.755 / 0.671 and 0.932 / 0.850 / 0.704 / 0.503), consistent with the abstract.
- **Healing** (`w06-heal/README.md`, `data/night1103/w06-heal.txt`, d1104/d1105): 283 vectors and 554K values; Adam
  (0.9, 0.99), lr 1e-3, 16 warm-up steps, cosine, |log| ≤ 0.3, evals every 32 steps with patience 4, 48 held-out
  search documents; oracle 0.432 / 0.377, held-out-stopped 0.822 / 0.619, 31% / 61% of the oracle's gain; last
  quarter 45% / 41%; gradcos passes; library 79–85%, polish 96–97%; K2 0.708–0.721; K4 0.949 (seed 0); single pass
  0.995; ~16 min per 512 steps; `figs.py` base values 0.087072 / 0.420164 match the run logs.
- **Smaller items:** CD −0.7% on every tensor, stacking with the cubic codebook; i8c −1.7 / −2.7% and the null over 6
  seeds; damping 0.005 / 0.025. A1: 0.865 / 0.833 at K2.5, 0.849 → 0.828 over K1.5–4, layers 23–36 at 0.68–0.75,
  the permuted control 0.998–1.001 on 16 layers; Fig. a1 matches.
- **Fig. frac:** 14 tensors, median curve; the sub-1 points are K0.5 / K0.75 only, consistent with the caption.
- **Figs. board and speed:** plotted straight from the board JSON, so they match it.
- **Table 2, other rows:** Sketch A +2% vs Σdy²; denoise 1.031 / 1.10; all-tensor asym 1.53× / 2.31×; analytic
  SwiGLU cosine 0.86; per-group scales 1.3–1.8% better at equal K but 8–20% worse at equal bits; upstream rule +2.5%
  (z 2.1); seed spread 0.5%; R1 6.6×; row-slab ~0.05 bit; heads above K6 5–16× less error; 2-bit Lloyd; re-ranker
  0.157 / 0.127 / 0.118; saturation null (its data includes a 5.1–20 bpw bin); dead units ~0.03%; +14% throughput;
  flat cost from 64 to 8,704 tiles.
- **Noise floor:** chunk 2,048 identical to whole; 512 / 64 → 7e-4, top-1 98.8%; the 9-bit entry 2.83e-4.
- **Pass rules:** swj, order, healing, single pass, broader data, K4 / K5, A1 and int4 scope match their READMEs.
- **Compute:** 27B collection timing; one level ~2.5–3 GPU-hours.
- **Sizes** (2.0, 2.5–4.5, 5.0, 6.0; 1.25–1.75 research points; low-bpw ladder from 1.5 down) match the 11-04 decisions
  (LOG:71-75, `docs/ROADMAP.md:8`).
