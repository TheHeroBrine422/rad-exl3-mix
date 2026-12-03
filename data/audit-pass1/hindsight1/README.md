# Hindsight idea test 1 (prep, 12-01; not run — needs iceman after full7)
Question: from chunks that predate a known later improvement (answer not in the chunk), does the reviewer propose it on its own?
- targets.json: 5 known wins (H1 one process per card, H2 KV presize, H3 lr halves per 0.5 bpw, H4 plain KL beats MSE objectives,
  H5 xgap gap corpus), discovery time, problem terms, answer terms (chunks containing them are excluded as leaks).
- picks.json: `python3 -P xcorp/hindsight_pick.py data/audit-pass1/view-full7 targets.json --per 3`; chunk time = the raw event time of
  its last item (session file names are only start times: the lead session spans weeks).
- **Lead must vet the picks before running** (term matching is crude): H2 c000958 (11-27 11:42 PM, during the FIN25/FIN30 OOMs) and
  H3 c000933 / c000935 (11-22) look on-topic; H1's picks (11-07 / 11-09) predate the pipeline crash (11-23), so pick by hand from
  11-23..11-25; H4 / H5 picks to check.
- Prompt (own-reasoning lens, no answer given): "Here is our work on PROBLEM. Without assuming our approach was right, propose the 3
  best alternative approaches, each concrete and testable, ranked." Score: HIT if a proposal names the known answer's mechanism.
  Run each chunk 2x (sampling noise). Compare with the pass-1 prompt's cards on the same chunks.
