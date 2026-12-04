# Gradient-based tensor sensitivity (one backward pass) — handoff

What it is, how to run it, how well it works, and where it breaks. From INDEX #240 (w250 phase 0, 2026-12-03), measured on
Qwen3.5-0.8B; not yet checked on a large model.

## The idea in one paragraph

To rank which tensors hurt most at their current quantization, you normally swap each one back to bf16 and re-measure KL: one
eval per tensor. Instead, take the gradient of the KL loss once and score every tensor at the same time. With the model already
quantized, let G = dL/dW for each linear, where L is the mean KL(teacher bf16 || quantized student) over scored positions. The
predicted KL change from putting tensor W back to its original weights is, to first order,

    gain(W) ~ <G, W_quant - W_bf16>        (elementwise product, summed; no 1/2 factor needed for ranking)

which is one dot product per tensor. A variant (NariQ, arXiv 2611.26157 sec. 2) averages 1/2 <G, W_c - W_k> over the other widths
k of a ladder (ell_c); it ranks about the same and needs every ladder member.

## How to run it

1. Load the quantized student as trainable full-precision weights (the dequantized values), and the bf16 teacher.
2. For N windows of calibration text (we used 256 windows of <= 2048 tokens): forward both, loss = mean KL over scored
   (model-written) positions only, one backward, accumulate each linear's `weight.grad` in fp32. Gradient checkpointing keeps
   memory sane. No optimizer step; this is one pass over the data.
3. For each tensor: score = <G_sum, W_quant - W_bf16> computed in fp64. Rank by score (bigger = more KL recoverable).
4. Optional: also compute it against other widths (W_quant at K vs K+1) to price "one more bit" per tensor.

Reference code (repo `rad-exl3-mix`): `experiments/240-qad-ready-format-fields/phase0.py` (`grad` mode = steps 1–3,
`swap` mode = the measured swaps used to validate it), `analyze0.py` (the comparison tables). The model wrapper is that folder's
`w250lib.py` (`heal.Teacher`, the student's `lin` dict of linears).

Cost on the 0.8B: 256 windows, one backward each (about the price of a few hundred QAD steps), vs 150 separate KL evals for
the measured swaps.

## How well it works (0.8B, 150 trunk linears, n = 150 per row)

Spearman rank correlation with the measured "swap this one tensor to bf16" KL gain:

| quantization | first-order <G, dW> | NariQ ell_c |
|---|---|---|
| uniform K2.5 | 0.95 | 0.92 |
| uniform K4 | 0.92 | 0.88 |
| family mix | 0.97 | 0.95 |

- Per type it is strong for the MLP tensors (0.88–0.98) and GDN z / qkv (0.5–0.94), **weak for attention q / o / v**
  (as low as 0.1–0.4, but only 6 tensors each, so those numbers are noisy).
- The ranking is fairly stable across quantization assignments (Spearman 0.78–0.92 between assignments).
- **Absolute values are off by about 2x**: summed first-order predictions were 0.50 where the measured total was 0.26 at K2.5.
  Use it to rank and screen, not as a calibrated cost.

## Where it is useful / not

- Good: picking which tensors to give more bits or to keep higher precision, screening candidates before measured swaps, a
  per-tensor prior for an allocation search (measure only the uncertain ones).
- Not good: replacing measured costs in a knapsack (scale is off), attention tensors (verify those by measurement).
- It measures sensitivity of the quantized model at its current state; after QAD or a big allocation change, recompute.
- Not tested yet: large models, MoE experts (expect noise for rarely routed experts: weight the windows by routing),
  whether 256 windows is enough at scale (our Hessian convergence work suggests a few hundred sequences is typical).
