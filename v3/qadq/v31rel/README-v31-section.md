## V3.1: QAD-healed versions (`v3.1-qad/`)

`v3.1-qad/vram/` and `v3.1-qad/host-embed/` hold **V3.1** versions of the 2.00 / 2.50 / 3.00 / 3.50 / 4.00 files: the same
trellis codes as the V3 file of that size, with the per-row / per-column scales retrained by quantization-aware distillation
(QAD) against the bf16 model on ~14.8M scored token positions (calibration-style chat, agentic traces, long and multilingual
documents). Same size, same format, same speed — a drop-in replacement for the V3 file of the same size.

**Which variant:** we recommend the `host-embed/` files. The token table stays in bf16 in host memory instead of a quantized copy on
the card, so they use 0.25–0.5 GiB less VRAM at these sizes and are slightly more accurate (~3–5 % lower KL), at no measurable speed
cost (prefill and decode within ±0.4 % of the `vram/` file on an RX 9070 XT). The `vram/` files are what the leaderboard scores.

### How much better

Mean KL divergence from bf16 per scored (model-written) position, V3 → V3.1, with the ratio and a 95 % paired per-document bootstrap
interval (bold = the interval excludes 1). Two read sets, neither used for training or for choosing anything:

- **Public** — the challenge's public corpus (596 documents, ~1.2M scored positions): the same kind of text the leaderboard scores.
- **New gap text** — 356 documents (~700k scored positions) we never collected before, from public sources not used anywhere in our
  pipeline: long documents, multilingual text and chat, agent / tool traces, code — the kinds of text where quants lose most.

| Size (bpw) | Public V3 | Public V3.1 | Public ratio [95 % CI] | Gap V3 | Gap V3.1 | Gap ratio [95 % CI] |
|---|---|---|---|---|---|---|
| 2.00 | 0.0912 | 0.0700 | **0.767** [0.634, 0.859] | 0.1314 | 0.1042 | **0.793** [0.722, 0.850] |
| 2.50 | 0.0407 | 0.0368 | **0.904** [0.865, 0.930] | 0.0646 | 0.0551 | **0.853** [0.781, 0.906] |
| 3.00 | 0.0209 | 0.0198 | **0.948** [0.919, 0.965] | 0.0376 | 0.0326 | **0.867** [0.785, 0.940] |
| 3.50 | 0.0111 | 0.0104 | **0.936** [0.875, 0.980] | 0.0200 | 0.0180 | **0.901** [0.842, 0.969] |
| 4.00 | 0.00613 | 0.00591 | **0.964** [0.941, 0.988] | 0.0106 | 0.0103 | **0.963** [0.950, 0.974] |

V3.1 is better at every size on both: −23 % / −21 % at 2.00, shrinking to about −4 % at 4.00. On a third set of deliberately unusual
text (rare scripts, math / LaTeX, legal, structured data, poetry, 137k–196k-token documents) it is also better at every size (−13 % at
2.00, −1.5 % at 4.00), with no category worse beyond noise.

Scores are our own reads of the `host-embed/` files (KL against bf16 reference distributions recorded on the same documents, whole
documents, user input and tool output not scored). The `vram/` files give the same V3.1 / V3 ratios within ~0.03.
