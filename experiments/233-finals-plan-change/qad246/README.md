# w246 — finals plan with ≤1 active deep trace per DP rank

Copies only; no deploy. Branch `exp/qad246-plan` from `eb785a94`. The plan and its full document ids stay on box2
at `/data/q27/w246/out/plan246.json` (SHA256 `53d6365112dbfc1d5dca984a917f2871998f42f21402040607735f397b14fc38`);
small summaries are in `data/qad246/`.

- `plan246.py` — `plan231.py` plus the optional `max_deep_per_rank` (default 0 = off). Admission in `take()` picks
  the eligible rank with the fewest active deep streams; a rank at the cap cannot take a due trace, and
  `trace_hold` applies only to eligible ranks. With the option off, plans are byte-identical to plan231.
- `mkspec246.py` — copies the w236 spec except for the deep starts and `max_deep_per_rank = 1`. The 8 traces come
  from the reference plan in admission order (2 short + 6 long); alternating ranks give 1 short + 3 long each.
  Starts are chained per rank with `--gap` (chosen 75) and kept non-decreasing; a trace ending at/after the
  budget step is an error.
- `testplan231.py` (unchanged) + `testplan246.py` — VM CPU gates on synthetic goldens, including byte equality
  with plan231 when the option is off.
- `checkplan246.py` — box2 CPU gate on the real plan (run from `/data/q27/w236` with qenv.sh's `$PY`,
  `TRAINER`, `IN`, `CHUNKS`, `CALIB` exported); compares inventory, exclusions, shares, deep rows, trace
  concurrency and `qad220 build_data --plan231` items/steps.
- `sum236.py` (unchanged, in `experiments/227-v31-finals/`) produces `data/qad246/plan246-summary.json`; `sweep-summaries.json`
  records the starts/gap search.

Reproduce (box2):
```
cd /data/q27/w236
python3 /data/q27/w246/code/v3/qad246/mkspec246.py spec236.json plan236.json \
  /data/q27/w246/inv/spec246.json --gap 75 --budget-step 1183
python3 /data/q27/w246/code/v3/qad246/plan246.py /data/q27/w246/inv/spec246.json \
  /data/q27/w246/out/plan246.json --steps-tsv /data/q27/w246/out/steps246.tsv
source /data/q27/queue/code/tools/qad/qadq/qenv.sh box2
export TRAINER=$TRAINER OUT=/data/q27/w246/out IN=$IN CHUNKS=$CHUNKS CALIB=$CALIB
$PY /data/q27/w246/code/v3/qad246/checkplan246.py spec236.json /data/q27/w246/inv/spec246.json \
  /data/q27/w246/out/plan246.json inv/plan236-summary.json /data/q27/w246/out/cpu-gate.json
python3 /data/q27/w236/code/v3/qad236/sum236.py /data/q27/w246/out/plan246.json \
  /data/q27/w246/out/steps246.tsv > /data/q27/w246/out/plan246-summary.json
```
