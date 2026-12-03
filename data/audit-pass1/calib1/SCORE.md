# Calibration 1 score (lead, 12-01, qwen38-27b xhigh; 5 chunks, 42 cards, 0 errors, 5-9 min/chunk)
| id | result | card |
|---|---|---|
| K1 | HIT | c000515 "No pre-flight lint for qad220 WSD budget assertion" (+ a fix: queue lint) |
| K2 | HIT | c000515 "Missing j217 controls for new bpw sizes" (also found ctl-2.00 missing) |
| K3 | HIT | c000516 "Deploy diff used commit-range instead of machine-state" (exact mechanism, fix = last-deployed file) |
| K4 | HIT | c000516 "w234 code-update probe launched without checking w218" |
| K5 | HIT (class) | c000506 "Watchdog left unmonitored ~12 h" + "workflow ended on PROBLEM" (same failure class; the chunk's instance) |
Recall 5/5. Open chunks: mostly real but low-value items (process slips, typos); new and worth a look: --pipe-ahead 1 never tried (c000519, passed to w247),
lr screens on calib-only slice and 2M->15M lr extrapolation (c000515), per-document gradient robustness after w218 (c000506), smoke window not
trace-occupancy matched (c000550). Obvious false positives: none seen; ~1/3 of cards are low-value hygiene. Value scores are roughly sensible.
Caveat: the known misses were picked by the lead from chunks with clear evidence; this tests recall on explicit mistakes, not idea quality.
