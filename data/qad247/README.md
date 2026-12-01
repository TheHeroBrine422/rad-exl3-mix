# w247 — plan246 deep-window gates (raw data)

- `raw/progress.log`: every verdict line (`W247 <variant> <gate> PASS|FAIL …`); `raw/cards.log`: card-lock takes and releases.
- `raw/<variant>/<gate>/`: `train.jsonl` (per-step records), `smk.json` (`smk236.py` summary), `mem.log` (MemAvailable GB + VRAM
  GiB for GPU 0–3 every 10 s), `run247.txt` (rank PIDs, trainer md5, full args); `raw/<variant>/variant.txt` / `gate.log`.
- `raw/rss.log`: per-process VmRSS / RssAnon / RssFile / RssShmem (GiB) every 10 s (`rss247.sh`).
- `raw/G1-25/snap-w2.50-754/{analysis,detail}.txt` (= `snap-G1-w2.50-754-*.txt`): the stage-0 OOM snapshot summary
  (`analyze245.py` / `detail245.py`). The 306 MB pickle stays on box2 (`/data/q27/w247/G1-25/snap-w2.50-754/rank0-oom.pickle`).
- `plan246-steps.tsv`: plan246's per-step predicted cost / carried tokens per rank (`steps246.tsv`, which windows were picked from).

Variants: G1 / G1-25 = G (md5 93f85f46) + FIN30+ flags; G2-25 = + `--pipe-ahead 2` (pool 16); G2-40 = + `--pipe-ahead 2
--park-pool-gb 12` (4.00 windows, then 2.50 smoke); G2p12-25 = G2-40's flags on 2.50 windows 754 + 1080; ref-40 / ref-25 = the deployed
trainer (md5 c76c8196), the same flags, 1 step a window. Rerun: `v3/qad220/w247/gate247.sh` (header has the env).
