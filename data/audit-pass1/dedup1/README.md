# Dedup calibration 1 (lead, 12-02): harrier-oss-v1-0.6b on iceman, sts_query prompt
Cards: 5642 (full7 + full5 qwen/hy4flash + calib1), text = title | claim | mechanism | better_option. `python3 -P xcorp/card_embed.py`.
Cosine is compressed (decoder embedder): all-pairs median 0.768, p99 0.831; nearest-neighbour median 0.878, p90 0.922.
Labels (lead, by hand, 72 nearest-neighbour pairs, 12 per band; Y = same issue (incl. the same recurring issue in another session),
P = related (same incident / class, different point), N = distinct): see pairs-labelled.json.
| NN cosine | Y | P | N |
|---|---|---|---|
| ≥ 0.94 | 12 | 0 | 0 |
| 0.92–0.94 | 12 | 0 | 0 |
| 0.90–0.92 | 10 | 2 | 0 |
| 0.88–0.90 | 11 | 1 | 0 |
| 0.86–0.88 | 3 | 6 | 3 |
| < 0.86 | 0 | 3 | 9 |
Starting cutoffs: **auto-merge ≥ 0.90**, **LLM judge 0.86–0.90** (Y / P / N / contradicts), **distinct < 0.86**. Caveats: only top-1
neighbours were sampled (recall of duplicates ranked 2–10 is untested), one labeller, cosine depends on the prompt and text fields.
Many Y pairs are the same issue found in different sessions — the cluster count is itself the signal. Next: label 40 pairs from ranks 2–10
and 30 random pairs in 0.86–0.90 to check recall; then the LLM judge prompt for the middle band.

## Calibration 1b (12-02): neighbours at ranks 2–10 (32 pairs)
≥ 0.90: 16 / 16 same. 0.86–0.90: 6 same / 8 related / 2 distinct. **Cutoffs adopted (user 12-02): auto-merge ≥ 0.90, Qwen judge
0.86–0.90, distinct < 0.86.** "Related" pairs (same incident or class, different point) stay separate cards linked in one cluster, so the
judge answers same / related / distinct / contradicts.

## Judge check 1 (12-02, qwen38-27b xhigh, judge_prompt.md, 60 labelled pairs with cos 0.84-0.91; judge-check.json)
| lead \ judge | same | related | distinct |
|---|---|---|---|
| same (30) | 11 | 19 | 0 |
| related (19) | 2 | 17 | 0 |
| distinct (11) | 1 | 10 | 0 |
The judge never says "distinct" and calls most true duplicates "related": precision of "same" 11/14, recall 11/30. Usable only if
"related" also links into the cluster; it can't separate related from distinct. To revisit with the user (prompt with examples, or pairwise
"would one card fully cover the other? yes/no").
