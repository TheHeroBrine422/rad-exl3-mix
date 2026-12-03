# w124 #164 pass 2 (box2 R9700, card 3, 11-13 ~0:15–2:35 AM CST)

- `res5/` (wm5): first A8 whole-model run; `kld-K4A-frozen` (today's kernels, K4.125 trunk with act a8g128 on the 336
  trunk weights: 0.0798193) and the dev run that hung in exl3i_a8_gemmd (FUSE; log in `kld-K4A-off.log`).
- `res7/` (wm7, dev = d517103 FUSE opt-in): K4A KLD AQ off / on (rows = frozen), today's kernels' K4A e2e rounds, IQR runs
  without a media decoder (every image refused: 501). Its dev servers stopped at startup (fixed in a3799b5).
- `res8/` (wm8, dev = a3799b5): AQ KLD at K2.625 / K6.25 (frozen / off / on, rows identical), `kld-K4A-on-prof`
  (--profile-ops), K4A e2e frozen / AQ off / AQ on x 2 rounds (`ask-*`: 8k prefill + sanity, `ask32-*`: 32k prefill,
  `dstep-*`: decode C 1), K25A / K65A e2e off / on.
- `res9/` (wm9, dev = 639ad2f, the media radiance from `tools/ffbuild.sh`): K4AV (K4A trunk + vision tower + DFlash2):
  `info-K4AV.txt`, text KLD, image + text generations (`img-*.jsonl`, `txt-*.jsonl`: top-20 logprobs) for OFF / ON
  (ours, spec off / on), IQRoff / IQRon, REF (stock bf16 layer_offload: segfaulted on the first image), `dcmp-*`
  (per-step KL and token identity), `dstep-*` (600-token requests: the spec-on rows are flagged "count moved"),
  `metrics-*` (draft acceptance).
- `res10/` (wm10, stopped for the report): `kld-K4AV-frozen` (rows = dev7's), one OFF dstep.
- `tools/`: the run scripts, `genimg.py` (image prompts), `ffbuild.sh` (FFmpeg 7.1.1 + radiance with a media decoder),
  `IMAGES.md` (where the nine pictures come from). `*.rows` and full server logs are not copied (summaries:
  `serve-*.log.summary`).
