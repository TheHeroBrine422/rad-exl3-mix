# w271 step 3: jc228 KL reads of the per-rate INT8 VERIFY start row (pooled only)

`s3-kl-summary.json`: the pooled lines of `experiments/271-oot-perf-pass-3/s3cmp.sh` (cmpJ.py, scored rows, per-document
bootstrap; golden-jc228, 642 docs, 737,597 scored rows, 64-row launches, box2 R9700). Per-document lists (`worst`) are left out
(calib-derived, per document). Raw `.rows` stay on box2 `/data/q27/w271/scores/`.
Arms: off / old = w261's `hd-qK-t64` / `i8-qK-t64`; lo32 = only rates <= K4 on int8 rows; lo48 = rates <= K5; new / newr = the
3-tier rule (old / rebased base); offr = switch off on the rebased base.
