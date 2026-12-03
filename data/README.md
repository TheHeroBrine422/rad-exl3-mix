# data/

Result tables and raw per-run data, one folder per topic. Mapping topic -> INDEX number -> experiment folder (generated 2026-12-03 from the reorganization map; `INDEX #` empty = no INDEX row, see the note).

Directories that used to sit inside code trees now live here: `e3-settle/` (was `v3/e3/settle/data`), `e3-sweeps/` (`v3/e3/data`), `yaqa-27b/` (`v3/yaqa/data`), `bench-misc/` (`v3/bench/data`).

Not tracked (kept on disk): `*.rows` / `*.rows.gz` per-position KLD rows (large, re-creatable from the scoring runs).

| topic | files | INDEX # | experiment folder / note |
|---|---|---|---|
| `data/a1` | 2 | 81 | experiments/081-faraway-a1 |
| `data/a8rows173` | 119 | 173 | experiments/173-sensitivity-model-kfit3 |
| `data/ab178` | 73 | 178 | experiments/178-gdn-ab-quantized |
| `data/ab17802` | 43 | 178 | experiments/178-gdn-ab-quantized |
| `data/alloc193` | 17 | 193 | experiments/193-alternative-allocators |
| `data/alloc193b` | 3 | 193 | experiments/193-alternative-allocators |
| `data/asym27` | 22 | 105 | experiments/105-writers-asym-27b |
| `data/audit-pass1` | 24 |  | UNMAPPED |
| `data/bench375` | 79 |  | BetterBench ds8 3.75 vs IQR-V4 (LOG 11-19): no INDEX row |
| `data/cptc` | 18 |  | cptc workstream |
| `data/d1103` | 1 | 87 | experiments/087-sibling-sequential-hessians |
| `data/d1104` | 3 | 89 | experiments/089-frozen-code-healing |
| `data/d1105` | 1 | 89 | experiments/089-frozen-code-healing |
| `data/data4070` | 3 |  | housekeeping inventory of the 4070 /data (12-02) |
| `data/decode176` | 78 |  | UNMAPPED |
| `data/decode17602` | 1570 | 176 | experiments/176-decode-speed-table |
| `data/docstat` | 1 | 128 | experiments/128-hout-in-mixed-k |
| `data/ds41` | 2 |  | ds41 workstream |
| `data/ds41-baseline` | 31 | 212 | experiments/212-ds41-baseline |
| `data/ds41-kv` | 4 |  | ds41 workstream (w216) |
| `data/ds41-port` | 11 |  | ds41 workstream (w216) |
| `data/ds41-quant` | 432 |  | ds41 workstream (w211) |
| `data/e10` | 1 |  | E10 census, no row |
| `data/e3` | 342 |  | e3 sweep data (tools/e3) |
| `data/emb174` | 15 | 174 | experiments/174-embedding-options |
| `data/emb17402` | 16 | 174 | experiments/174-embedding-options |
| `data/emb17403` | 156 | 174 | experiments/174-embedding-options |
| `data/emb198` | 1 | 204 | experiments/204-mad-head-donors-7.0 |
| `data/emb2` | 22 | 119 | experiments/119-emb-head-representation-study |
| `data/ernie-grid` | 5 | 226 | experiments/226-heph-vs-mad |
| `data/floor202` | 1 | 202 | experiments/202-top-band-floor |
| `data/harrier` | 17 |  | harrier w248 |
| `data/hash177` | 1636 | 177 | experiments/177-hash-codebook-revisited |
| `data/hconv` | 2 | 33 | experiments/033-yaqa-output-hessians |
| `data/heal-curves` | 1 | 89 | experiments/089-frozen-code-healing |
| `data/hemb197` | 170 | 197 | experiments/197-head-embedding-vs-kl-iqr |
| `data/heph235` | 114 | 226 | experiments/226-heph-vs-mad |
| `data/iqr206` | 81 | 206 | experiments/206-iqr-v4-on-phase2 |
| `data/keptn-hy4` | 3 |  | B17 keptn hy4 recipe |
| `data/kliqr194` | 93 | 194 | experiments/194-kl-iqr-v1-check |
| `data/knap` | 10 |  | V2 knap data (releases/v2) |
| `data/lc186` | 99 | 186 | experiments/186-persian-doc-and-strata |
| `data/levels` | 903 | 58 | experiments/058-full-uniform-requant-ladder |
| `data/lr222` | 6 | 222 | experiments/222-per-size-lr-screens |
| `data/mad17703` | 42 | 177 | experiments/177-hash-codebook-revisited |
| `data/mad205` | 98 | 205 | experiments/205-mad-only-swap-check |
| `data/night1103` | 8 | 33 | experiments/033-yaqa-output-hessians |
| `data/pf184` | 118 | 184 | experiments/184-prefill-gemm-pass |
| `data/picks203` | 5 | 203 | experiments/203-v3-final-picks |
| `data/pin250` | 2 |  | pin250 (KV park copy, dad1 check) |
| `data/pool188` | 7 |  | UNMAPPED |
| `data/profile` | 1 |  | rxq PROFILE.md inputs |
| `data/public-v3` | 2 | 208 | experiments/208-public-eval-release |
| `data/q1104` | 3 | 89 | experiments/089-frozen-code-healing |
| `data/qad165` | 90 | 165 | experiments/165-scale-only-qad-pilot |
| `data/qad181` | 114 | 181 | experiments/181-qad-scale-up |
| `data/qad191` | 199 |  | UNMAPPED |
| `data/qad196` | 199 | 196 | experiments/196-qad-pilot-restricted |
| `data/qad198` | 82 | 198 | experiments/198-qad-soup |
| `data/qad200` | 111 | 200 | experiments/200-qad-noise |
| `data/qad214` | 42 |  | V3.1 pilot era w214-w223: no INDEX row |
| `data/qad215` | 119 |  | w215 ledger only |
| `data/qad217` | 173 |  | w217 judge j217: no INDEX row |
| `data/qad218` | 160 | 225 | experiments/225-code-update-probe |
| `data/qad220` | 9 |  | trainer unit tests |
| `data/qad222` | 4 | 222 | experiments/222-per-size-lr-screens |
| `data/qad223` | 18 |  | w223 int8 a8g128: no INDEX row |
| `data/qad224` | 28 | 215 | experiments/215-value-remap-probe |
| `data/qad225` | 65 | 213 | experiments/213-two-card-qad |
| `data/qad226` | 17 | 214 | experiments/214-deep-context-qad |
| `data/qad228` | 11 | 216 | experiments/216-qad-continuation-arms |
| `data/qad230` | 14 | 220 | experiments/220-teacher-data-sets |
| `data/qad231` | 23 |  | w231 plan231 mixed-length plan: no INDEX row |
| `data/qad232` | 7 | 221 | experiments/221-v31-finals-goldens |
| `data/qad233` | 115 | 233 | experiments/233-finals-plan-change |
| `data/qad236` | 23 | 227 | experiments/227-v31-finals |
| `data/qad239` | 5 |  | w239 KVPrefixView: no INDEX row |
| `data/qad242` | 13 | 229 | experiments/229-finals-oom-diagnosis |
| `data/qad243` | 9 | 230 | experiments/230-fin30-growth-wall |
| `data/qad245` | 10 |  | UNMAPPED |
| `data/qad246` | 6 |  | UNMAPPED |
| `data/qad247` | 113 | 234 | experiments/234-finals-deep-window-gates |
| `data/qadq` | 13 |  | global QAD queue results (tools/qad/qadq) |
| `data/quantizer-native` | 202 |  | quantizer-native workstream w209.. |
| `data/rad10` | 88 | 170 | experiments/170-rocm-10.1-box2-ds8-radiance |
| `data/rad10perf` | 112 | 164 | experiments/164-kernel-perf-pass |
| `data/refit` | 310 | 169 | experiments/169-pass1-calibration-swaps |
| `data/rerank187` | 148 | 187 | experiments/187-move-prediction |
| `data/searchperf` | 23 | 161 | experiments/161-search-perf-pass |
| `data/searchv3` | 71 | 166 | experiments/166-v3-search-driver |
| `data/slices195` | 17 | 195 | experiments/195-slice-program |
| `data/spacing224` | 5 | 224 | experiments/224-k-grid-spacing |
| `data/step179` | 108 | 179 | experiments/179-whole-step-decode-pass |
| `data/strata186` | 30 | 186 | experiments/186-persian-doc-and-strata |
| `data/strata190` | 13 | 190 | experiments/190-cooldown-slices |
| `data/strata190cd` | 19 | 190 | experiments/190-cooldown-slices |
| `data/strata190ef` | 15 | 190 | experiments/190-cooldown-slices |
| `data/tails` | 2 |  | tail-stat rule data (#33-27 / pcmp) |
| `data/v2` | 8 |  | V2 release data |
| `data/v3` | 14 |  | V3 early data / pricing |
| `data/v31final` | 35 | 234 | experiments/234-finals-deep-window-gates |
| `data/vision182` | 68 | 182 | experiments/182-vision-kld-eval |
| `data/vload185` | 155 | 185 | experiments/185-search-eval-overhead |
| `data/w201` | 35 | 201 | experiments/201-f16-activation-t183-reads-6.5 |
| `data/w241` | 14 | 228 | experiments/228-frankenmerge |
| `data/w253` | 404 |  | w253 oot equivalence: no INDEX row |
| `data/xgap` | 10 | 217 | experiments/217-xgap-v1 |
| `data/yaqa08` | 19 | 33 | experiments/033-yaqa-output-hessians |
| `e3-settle` | (moved from the code tree) |  | tools/e3 + experiments (settle workers) |
| `e3-sweeps` | (moved from the code tree) |  | tools/e3 |
| `yaqa-27b` | (moved from the code tree) |  | experiments/033-yaqa-output-hessians |
| `bench-misc` | (moved from the code tree) |  | tools/knapsack, experiments/045 |
