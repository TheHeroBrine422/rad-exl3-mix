# w271 step 3: jc228 KL reads of the per-rate INT8 VERIFY start row (pooled only)

`s3-kl-summary.json`: the pooled lines of `experiments/271-oot-perf-pass-3/s3cmp.sh` (cmpJ.py, scored rows, per-document
bootstrap; golden-jc228, 642 docs, 737,597 scored rows, 64-row launches, box2 R9700). Per-document lists (`worst`) are left out
(calib-derived, per document). Raw `.rows` stay on box2 `/data/q27/w271/scores/`.
Arms: off / old = w261's `hd-qK-t64` / `i8-qK-t64`; lo32 = only rates <= K4 on int8 rows; lo48 = rates <= K5; new / newr = the
3-tier rule (old / rebased base); offr = switch off on the rebased base.

`c271-kl-summary.json` (w271c, 12-05): the kernel-options reads on stock radiance 2.5.0 + keptn main e6bd56b (`c271cmp.sh`):
`ko-qK` = build k (automatic INT8 VERIFY, no environment), `re1-qK` / `re0-qK` = the rebased `-2` head acebe22 with
`KTQI_INT8_VERIFY=1` / unset; `cmp271c-ko-*` (auto vs env: byte-identical at 4.00 / 5.00 / 6.00) and `cmp271c-re*` (acebe22 on 2.5.0
vs w261's reads on 2.4.1).
