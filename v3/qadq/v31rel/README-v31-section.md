## V3.1: QAD-healed versions (`v3.1-qad/`)

`v3.1-qad/vram/` and `v3.1-qad/host-embed/` hold **V3.1** versions of the 2.00 / 2.50 / 3.00 / 3.50 / 4.00 files: the same
trellis codes as the V3 file of that size, with the per-row / per-column scales retrained by quantization-aware distillation
(QAD) against the bf16 model on ~14.8M scored token positions (calibration-style chat, agentic traces, long and multilingual
documents). Same size, same format, same speed — a drop-in replacement for the V3 file of the same size.

**Which variant:** we recommend the `host-embed/` files. The token table stays in bf16 in host memory instead of a quantized copy on
the card, so they use 0.25–0.5 GiB less VRAM at these sizes and are slightly more accurate, at no measurable speed cost (prefill and decode
within ±0.4 % of the `vram/` file on an RX 9070 XT). The
`vram/` files are what the leaderboard scores.

### Why the leaderboard won't show most of it

The challenge board scores a corpus drawn from the **calibration distribution** (chat / instruction text). V3 was already
calibrated on that distribution, so QAD's gain there is moderate and shrinks with size. Most of what QAD fixes is on text
**unlike the calibration set** — long documents, multilingual text and chat, agent / tool traces, code — which the board
doesn't measure. Two held-out read sets, never used for training or for choosing anything:

- **JV31** — 422 held-out documents (752k scored positions) from the calibration distribution: what the board measures.
- **JX31** — 270 held-out documents (402k scored positions, ≤ 64k tokens each) from our "gap" corpus: long documents, multilingual
  text and chat, agent / tool traces, code — where the V3 quants lose the most relative to bf16.

Mean KL divergence from bf16 per scored position (lower is better); ratio = V3.1 / V3 with a 95 % paired per-document
bootstrap interval; "better / worse" = documents where V3.1's KL is lower / higher.

| Size (bpw) | JV31 V3 | JV31 V3.1 | JV31 ratio [95 % CI] | better / worse | JX31 V3 | JX31 V3.1 | JX31 ratio [95 % CI] | better / worse |
|---|---|---|---|---|---|---|---|---|
| 2.00 | 0.0938 | 0.0769 | **0.820** [0.735, 0.876] | 413 / 9 | 0.1414 | 0.0999 | **0.707** [0.593, 0.819] | 243 / 27 |
| 2.50 | 0.0476 | 0.0412 | **0.865** [0.783, 0.930] | 388 / 34 | 0.0828 | 0.0545 | **0.659** [0.506, 0.830] | 248 / 22 |
| 3.00 | 0.0241 | 0.0224 | **0.929** [0.861, 0.975] | 361 / 61 | 0.0372 | 0.0334 | 0.899 [0.759, 1.036] | 231 / 39 |
| 3.50 | 0.01328 | 0.01300 | 0.979 [0.954, 1.009] | 306 / 116 | 0.0217 | 0.0177 | **0.815** [0.706, 0.930] | 211 / 59 |
| 4.00 | 0.00725 | 0.00683 | 0.941 [0.870, 1.015] | 291 / 131 | 0.01084 | 0.01087 | 1.002 [0.929, 1.079] | 201 / 69 |

Bold = the interval excludes 1. Reading it: at 2.0–2.5 bpw V3.1 is clearly better on both sets (−13 to −34 %). From 3.0 up the
calibration-style gain is small (within noise at 3.5 / 4.0); on text unlike the calibration set V3.1 still helps at 3.5 (−19 %),
and at 4.0 most documents improve (201 of 270) but the mean doesn't move (a few documents got worse). In short: V3.1 is the
better choice at 2.0–3.5 bpw, especially for long documents, non-English text or agent work; at 4.0 it's a wash.

Scores are our own reads of the `host-embed/` files (KL against bf16 reference distributions recorded on the same documents, whole
documents); the `vram/` files differ only in the token table and land very slightly higher. The V3 numbers in
the tables above are on a different corpus and are not comparable to these.
