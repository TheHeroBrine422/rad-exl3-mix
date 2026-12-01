# harrier-oss-v1 vs sentence-transformers (w248)

Tools: `tools/harrier/` (README there). Report: `rad-local/workers/out/w248.md`.

- `ref/<model>/` — the sentence-transformers fp32 CPU reference over `tools/harrier/texts.json`:
  `vecs.npy` (normalised, texts.json order; NaN rows = not computed), `ids.json` (token ids per text,
  prompt included), `meta.json` (versions). 270m and 0.6b: all 44 texts. 27b: 30 texts — the 29 short
  ones (`--only short-en,short-q,short-emoji,zh,de,ru,py,sql,medium-en,p-web-short,p-sts-en,p-bitext-de,p-web-zh,rq0..rq7,rd0..rd7`)
  plus `long-license` (2324 tokens, past the 1024-token sliding window), from a checkpoint copy whose
  tokenizer_config.json drops `processor_class` (`hf/27b-st`).
- `check-<model>-<gpu|cpu>.json` — `check.py` output against radiance `exp/harrier` (gpu = dad1 RX 9070 XT
  gfx1201, cpu = colo host backend). `check-27b-cpu-long.json`: the long-license text alone.
- Window sensitivity (`tools/harrier/winsens.py`): the 27B reference on long-license with the sliding window
  widened to 32768 has cosine **0.360** to the true reference, so radiance's 0.99983 there confirms the
  1024-token window is applied.
