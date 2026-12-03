# experiments/241-jn-read-sets: report-only read sets JN-calib / JN-gap / JN-ood (w252, 12-02)

Three sets of public documents **never collected in any form** (not in calib / public / xcorp-v1 / xgap-v1, and not from the sources those used), recorded as bf16 goldens
and read on V3 vs V3.1 (host-emb and vram files, 2.00-4.00). Report-only: nothing is selected or tuned on them. Counts, licences, results: `data/v31final/jn/`, report `rad-local/workers/out/w252.md`.

| step | script | where | what |
|---|---|---|---|
| 1 | `src252.py SRC...` | colo | source registry (public HF datasets, licence per record kept), record adapters, candidate fetch (streamed shards, Qwen3.8 chat rendering as xgap / the challenge do, token counts, special-token / repetition / licence filters) -> `cand/<sid>.jsonl`. `--list`, `--listing` (cache of repo file lists), `--probe`. |
| 2 | `dd252.py build INDEX.npz` | colo | near-duplicate index: sampled (1/4) 13-gram windows of Qwen3.8 token ids of every document of calib + public + xcorp-v1 + xgap-v1 (90,206 docs, 36.8M windows; windows in >= 6 documents = boilerplate, ignored). `test` = self-test. |
| 3 | `select252.py` | colo | builds the three sets (JN-ood, JN-gap, JN-calib; a document used once), deduplicated against the index and against the accepted documents; writes chain232's chunk files and a no-text manifest. |
| 4 | `run252.py calib gap ood` | box2 | bf16 goldens (TP2, bf16 KV, top-512) with `../221-v31-finals-goldens/chain232.py` on a card pair taken through the global card locks (pair (2,3) or (0,1), whichever is free first). `W232_CARDS_A`, `W232_BLOCKING`, `W232_TP4=0` are the w252 additions to chain232. |
| 5 | `read252.sh CARD SPEC...` | box2 | the 60 reads (`<ver>:<variant>:<size>:<set>`), modelled on `/data/q27/v31rel/pub31.sh` / `pub31v.sh` (TP1, bf16 KV, host-emb files placement ram, vram files placement vram). |
| 6 | `analyze252.py` | box2 | paired per-document bootstrap (cmp214, as the finals' finread.py), per category, pooling with JV31 / JX31 only when the sets agree. |
| aux | `probe252.py`, `peek252.py` | colo | source scouting. |

Score prefixes: goldens `QROOT/slices/golden-jn{calib,gap,ood}`, reads `/data/q27/w252/reads/JN<set>-<ver>-<variant>-<size>.json(.rows)`.
