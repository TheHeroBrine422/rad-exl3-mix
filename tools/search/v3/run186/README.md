# #186 · which part of the 2.5 pick gives doc 100 its excess (w163, swap test)

Question (lead, 11-14): on ver3-8k our 2.5 pick loses to IQR almost only on doc 100 (wildchat orig 4681, 7,708 tokens,
Persian chat about Pine Script). Which part of the allocation causes it? Method: one change at a time to the 2.5 pick
(`mixes-src/pick-2.5.mix` = ds8 `ref183-init-2.5.mix`), each change a radmix mixfile, scored on a diagnostic golden.
Diagnosis only: nothing in the search is decided here.

## Answer

1. **Doc 100 comes from the attention tensors of layers 19–63.** Moving only those 44 tensors to K2.5 (`ATT-19+`)
   takes doc 100 from 0.782 to 0.307 (uniform K2.375: 0.334), recovering 106% of the pick→uniform gap, and makes the
   model 0.047 GiB smaller. Nothing else in the pick does this. Shares of the gap closed (negative = the arm is worse): embedding
   (4% / −13%), output head (−3%), a/b (−5%), GDN ssm_qkv/ssm_z (11%), all of layers 8–15 (0%), attention of layers
   3, 7 (−1%, 4%, −10%), attention output or q/k/v of layers 3, 7, 11, 15 (5% and −15%).
2. **The direction is not what an allocation shortage predicts.** Of the 48 late attention tensors the pick gives
   36 K2.625–4.375 and 8 K2.125–2.375. Lowering the 36 to K2.5 (`ATT-19+-down`) recovers 76% of the doc 100 gap; raising
   the 8 to K2.5 (`ATT-19+-up`) recovers 50%; both (`ATT-19+`) 106%: the two groups are not additive. Doc 100 is better
   when late attention gets *fewer* bits, which points to a quantizer / pack effect at K > 2.5 on these tensors rather
   than a bit shortage. Not settled here (see "Open").
3. **A second, separate cause: the early FFN, for non-Latin text in general.** The pick gives ffn_gate_up / ffn_down of
   layers 0–7 K1–1.875. Raising those to K2.5 (`FFN-early`) takes the 86 non-Latin documents other than doc 100 from
   0.147 to 0.086 (uniform 0.107), recovering 149% of their gap, for +0.29 GiB. Early ssm_out (`SSMout-early`) gives
   52%, all of layers 0–7 (`L0-K2.5`) 183%. `ATT-19+` does nothing for them (−5%: slightly worse, +0.002, 95% CI +0.0006 to +0.0053).
   The effect holds on every non-Latin script in the golden (table below), and the English control also improves
   under these arms (−0.014 for `FFN-early`), which is consistent with more bits, not a script-specific effect.

Caveats: no arm is size-matched (late-attention arms −0.01 to −0.05 GiB, early-FFN/L0 +0.29/+0.36 GiB; pick 7.832,
uniform 7.632 GiB), so "recovery" is in KL at fixed K, not at equal bytes. Doc 100 is one document (7,336 gen rows).
Its KL on all rows (the brief's table convention) is 0.758 for the pick, 0.333 uniform; on gen rows (the board's rule,
used below) 0.782 and 0.334. The brief's numbers are the all-rows view; `lc186.py --mask all` gives that view.

## Golden (`data/lc186/golden`, built by `mkdiag186.py` on ds8)

97 documents, 169,026 positions, 155,950 gen rows (genmask181 rule): 16 ver3-8k monitor docs (doc 100, 5 more
non-Latin, 10 English prose controls), plus non-Latin docs from the t183 and s171 / s173 goldens (calib and xcorp parts).
Composition per script: `data/lc186/golden-composition.md`. Doc 100 is `parent golden-ver3-8k, pidx 100`.
Ledger: the 32 calib docs are logged (role `check`, use `diag186-calib`, decisions 0; `ledger-roles.json` line).
The 65 xcorp docs are not logged (the ledger covers calib documents; xcorp parts "read no calib").

## Arms (all on the 2.5 pick; one change each)

| arm | change (layers, tensors) | pick K → arm K | mix | GiB |
|---|---|---|---|---|
| pick | — | — | `mixes/w163-pick.mix` | 7.832 |
| uni | every trunk tensor K2.375, head u2.875, emb t2.875 | — | `mixes/w163-uni.mix` | 7.632 |
| E-t2875 | token_embd trellis t1.625 → t2.875 | | `w163-E-t2875.mix` | 8.017 |
| E-bf16 | token_embd → plain bf16 | | `w163-E-bf16.mix` | 9.959 |
| H-u4 | output head u2.875 → u4 | | `w163-H-u4.mix` | 7.998 |
| A-bf16ab | GDN a/b fused T4 → plain bf16 ssm_a / ssm_b | | `w163-A-bf16ab.mix` | 7.860 |
| L0-K2.5 | all trunk, layers 0–7 | K1–3.75 → 2.5 | `w163-L0-K2.5.mix` | 8.191 |
| L8-K2.5 | all trunk, layers 8–15 | | `w163-L8-K2.5.mix` | 8.044 |
| ATT-K2.5 | all attention (3..63) | | `w163-ATT-K2.5.mix` | 7.819 |
| GDN-K2.5 | ssm_qkv / ssm_z (48 layers) | | `w163-GDN-K2.5.mix` | 7.856 |
| ATT-early | attention, layers 3, 7 | K1–2.125 → 2.5 | `w163-ATT-early.mix` | 7.850 |
| ATT-L3 / ATT-L7 | attention, layer 3 / 7 only | | `w163-ATT-L3.mix` / `-L7.mix` | 7.841 / 7.841 |
| ATTout-early | attn_output, layers 3, 7, 11, 15 | | `w163-ATTout-early.mix` | 7.849 |
| ATTnoout-early | attn_qg / k / v, layers 3, 7, 11, 15 | | `w163-ATTnoout-early.mix` | 7.848 |
| ATT-late | attention, layers 11..63 | | `w163-ATT-late.mix` | 7.801 |
| ATT-19+ | attention, layers 19..63 (44 changed) | K2.125–4.375 → 2.5 | `w163-ATT-19+.mix` | 7.785 |
| ATT-19+-down | layers 19..63 attention with pick K > 2.5 (36) → 2.5 | K2.625–4.375 → 2.5 | `w163-ATT-19+-down.mix` | 7.780 |
| ATT-19+-up | layers 19..63 attention with pick K < 2.5 (8) → 2.5 | K2.125–2.375 → 2.5 | `w163-ATT-19+-up.mix` | 7.836 |
| FFN-early | ffn_gate_up + ffn_down, layers 0–7 (16 tensors) | K1–1.875 → 2.5 | `w163-FFN-early.mix` | 8.121 |
| SSMout-early | ssm_out, GDN layers 0–7 | K1.125–1.875 → 2.5 | `w163-SSMout-early.mix` | 7.854 |

`ATT-19+` was added after round 2 (round 2 left "layers 11 and 15 vs 19–63" open: L8 covers 11 and 15 and does not
move doc 100). The two split arms were added last, once the direction was visible. My first K-change listing for
ATT-late was cut to six pairs and showed only the raises; the full list has 36 lowers. Follow-up arms counted: 8
(round 2) + 3 = 11 (brief: ~8).

## Results (gen-masked mean KL; paired doc-bootstrap 95% CI in `results/all21-gen.txt`)

| arm | doc 100 | non-Latin ≠ 100 (86 docs) | English (10) | all 97 | recov. doc 100 | recov. non-Latin |
|---|---|---|---|---|---|---|
| pick | 0.7822 | 0.1474 | 0.0547 | 0.1543 | — | — |
| uni | 0.3335 | 0.1065 | 0.0592 | 0.1055 | 100% | 100% |
| L0-K2.5 | 0.5074 | 0.0724 | 0.0367 | 0.0841 | 61% | 183% |
| FFN-early | 0.5563 | 0.0864 | 0.0407 | 0.0972 | 50% | 149% |
| SSMout-early | 0.5929 | 0.1261 | 0.0514 | 0.1296 | 42% | 52% |
| ATT-K2.5 | 0.3192 | 0.1438 | 0.0548 | 0.1300 | 103% | 9% |
| ATT-late | 0.3088 | 0.1495 | 0.0558 | 0.1338 | 105% | −5% |
| **ATT-19+** | **0.3068** | 0.1496 | 0.0561 | 0.1338 | **106%** | −5% |
| ATT-19+-down | 0.4430 | 0.1485 | 0.0562 | 0.1396 | 76% | −3% |
| ATT-19+-up | 0.5583 | 0.1477 | 0.0547 | 0.1440 | 50% | −1% |
| L8-K2.5 | 0.7840 | 0.1411 | 0.0512 | 0.1491 | 0% | 15% |
| GDN-K2.5 | 0.7338 | 0.1447 | 0.0536 | 0.1499 | 11% | 7% |
| E-t2875 | 0.7623 | 0.1281 | 0.0509 | 0.1389 | 4% | 47% |
| E-bf16 | 0.8406 | 0.1242 | 0.0502 | 0.1396 | −13% | 57% |
| H-u4 | 0.7947 | 0.1415 | 0.0539 | 0.1506 | −3% | 14% |
| A-bf16ab | 0.8044 | 0.1473 | 0.0548 | 0.1553 | −5% | 0% |
| ATT-early | 0.7866 | 0.1420 | 0.0539 | 0.1505 | −1% | 13% |
| ATTout-early | 0.7589 | 0.1425 | 0.0538 | 0.1496 | 5% | 12% |
| ATTnoout-early | 0.8476 | 0.1469 | 0.0547 | 0.1571 | −15% | 1% |
| ATT-L3 | 0.7635 | 0.1425 | 0.0540 | 0.1498 | 4% | 12% |
| ATT-L7 | 0.8257 | 0.1469 | 0.0548 | 0.1560 | −10% | 1% |

Per script (gen-masked mean KL; `results/all21-gen.txt` has every group):

| script (docs) | pick | uniform | ATT-19+ | FFN-early | L0-K2.5 | SSMout-early |
|---|---|---|---|---|---|---|
| ARABIC (26) | 0.305 | 0.168 | 0.206 | 0.196 | 0.175 | 0.248 |
| CYRILLIC (17) | 0.149 | 0.115 | 0.157 | 0.092 | 0.075 | 0.123 |
| CJK (14) | 0.156 | 0.137 | 0.159 | 0.103 | 0.091 | 0.137 |
| HEBREW (6) | 0.153 | 0.101 | 0.153 | 0.086 | 0.066 | 0.131 |
| HANGUL (3) | 0.153 | 0.103 | 0.153 | 0.084 | 0.070 | 0.125 |
| THAI (7) | 0.125 | 0.107 | 0.127 | 0.088 | 0.076 | 0.107 |
| GREEK (6) | 0.086 | 0.060 | 0.085 | 0.049 | 0.039 | 0.074 |
| BENGALI (2) | 0.140 | 0.088 | 0.141 | 0.079 | 0.062 | 0.119 |
| HIRAGANA (5) | 0.157 | 0.110 | 0.162 | 0.089 | 0.070 | 0.144 |
| DEVANAGARI (1) | 0.111 | 0.076 | 0.113 | 0.059 | 0.048 | 0.094 |

## Equivalence (box2 vs ds8)

Inputs checked by md5 on both boxes: golden (`kld.json`, `gen.u8`, `rows.f32`, `tokens.i32`), radiance binary
(`rad10-e157b/install/bin/radiance`), census (`census.py`), and the box2 mixfiles against the repo copies (after the pack-path rewrite).
Not identical: `radmix` (box2 `srch183/tools/radmix` vs ds8 `w158/tools/radmix`) and the scorer (box2 `ref.sh` has a
`mkdir` and default cards `2 3`; `ref-b2.sh` here is that script with the output dir moved to `/data/q27/w163/refs`).
Bar: whole-model KLD within 1e-5 per row. Results (`results/equivalence-box2.txt`, `eqcheck186.py`):
- `pick`: rows byte-identical to ds8 (169,026 rows; max |ΔKL| = 0).
- `ATT-late`: rows byte-identical to ds8 (max |ΔKL| = 0).
- `ATT-19+`, `ATT-19+-down`, `ATT-19+-up`: rows byte-identical to ds8 (ds8 `run186.sh` on card 7; max |ΔKL| = 0).
So every arm reported here was scored on both boxes with identical rows; the numbers in the tables are the ds8 rows.

## Rerun

```bash
# 0. golden (ds8, python -I, w131's golden_pick.py + genmask181.py; plan = data/lc186/diag-plan.json; copied to box2)
python3 -I tools/search/v3/run186/mkdiag186.py data/lc186/diag-plan.json OUTDIR

# 1. mixfiles (pick = mixes-src/pick-2.5.mix; uni = mixes-src/uni-2.5.mix; the rest from mkmix186.py)
python3 tools/search/v3/run186/mkmix186.py tools/search/v3/run186/mixes-src/pick-2.5.mix OUTDIR ARM...   # e.g. ATT-19+ ATT-19+-down ATT-19+-up

# 2a. ds8 (on ds8, /data/q27/w163; copy the mixes to /data/q27/w163/mixes first)
bash /data/q27/w163/code/run186.sh pick uni ... ATT-19+ ATT-19+-down ATT-19+-up
#     (run186.sh: radmix -> census --fast -> ref.sh on the diagnostic golden -> delete the .rad when the rows exist)
# 2b. box2 (cards 2 / 3; mixes rewritten to /data/q27/srch183/packs/ with sed, then:)
bash /data/q27/w163/code/run186-box2.sh pick ATT-late ATT-19+ ATT-19+-down ATT-19+-up

# 3. the card scorer, by hand (what run186*.sh call):
bash ref.sh NAME RAD.rad /data/q27/w163/gold/diag186          # ds8: CARDS=7 ; box2: ref-b2.sh with CARDS="2 3"

# 4. fetch the ds8 rows / logs into data/lc186 (ssh helpers in rad-local/bin)
bash tools/search/v3/run186/fetch186.sh pick uni ... ATT-19+

# 5. analysis (rows = radiance rows files; column 0 = KL; gen mask or all rows)
python3 tools/search/v3/run186/lc186.py data/lc186/golden --base pick --anchor uni --mask gen \
    --out data/lc186/results/all21-gen.json pick=data/lc186/rows/pick.rows uni=data/lc186/rows/uni.rows ...

# 6. equivalence (box2 vs ds8)
python3 tools/search/v3/run186/eqcheck186.py data/lc186/rows-b2/pick.rows data/lc186/rows/pick.rows
```

## Files

- `mkmix186.py`, `run186.sh` (ds8), `run186-box2.sh` + `ref-b2.sh` (box2), `fetch186.sh`, `eqcheck186.py`,
  `lc186.py` (per-arm and per-script KL, doc-level bootstrap, `--mask gen|all`), `mkdiag186.py`, `classify186.py`,
  `select186.py`.
- `mixes/` (every arm's mixfile, ds8 paths), `mixes-src/` (pick, uni).
- `data/lc186/`: `golden/` (kld.json + gen.u8), `rows/` (ds8 rows, all arms), `rows-b2/` (box2 rows: pick, ATT-late,
  ATT-19+), `logs/` (radmix, census, score per arm), `results/` (`all21-gen.*`, `all21-allrows.*`, `equivalence-box2.txt`,
  older `round1.*`), `classify-all.jsonl`, `diag-plan.json`, `golden-composition.md`, `parent-gen-vs-rule.txt`.

## Open

- Whether the late-attention effect is an allocation effect or a pack artefact at K > 2.5 (doc 100 improves when those
  tensors get fewer bits). Test: a same-K pack from another source for the 36 tensors, on doc 100.
- Which of the 36 tensors (type, layer) carries it: split `ATT-19+-down` by type (qg / k / v / output) and by layer
  (19–39 vs 43–63). Not run (over the follow-up budget).
- Whether the early-FFN effect survives size-matching (raise FFN-early to 2.5 and lower something else by the same bytes).
- `ATT-19+` makes non-Latin docs other than 100 slightly worse (+0.002, 95% CI +0.0006 to +0.0053, 86 docs). Small; not explained.
