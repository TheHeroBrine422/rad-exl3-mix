# data/v31final/jn: the w252 report-only sets (JN-calib, JN-gap, JN-ood) and their V3 vs V3.1 reads

Report-only (nothing is selected or tuned on them). Documents are public, from sources **not** used by calib / xcorp-v1 / xgap-v1; no text is stored here, only manifests.
Code: `v3/qad252/` (README there). Report: `rad-local/workers/out/w252.md`.

| file | what |
|---|---|
| `jncalib.manifest.jsonl`, `jngap.manifest.jsonl`, `jnood.manifest.jsonl` | one row per document, in golden order (`xg_id` jn<set>-<k> = line k): source repo / config, shard file, licence string of the record, tokens, scored rows, sha256 of the exact prompt text, dedup numbers (`dd`: sampled 13-gram windows, external hits / fraction against calib + public + xcorp-v1 + xgap-v1, internal hits against documents accepted earlier), JN-calib: the JV31 slot (`slot_orig` = calib index of the slot's JV31 document, `slot_tokens`, `mode` whole / cut) |
| `jv31-slots.json` | the 422 JV31 documents' category / kind / tokens / scored rows (the slot source of JN-calib) |
| `candidate-sources.json` | every source the candidate pools were drawn from: HF repo, documents / tokens fetched, skip counters |
| `tables.md` | per set: categories, sources with licences, dedup overlap summary |
| `analysis.md`, `analysis.json`, `analysis.docsums.json`, `analysis-headline.md`, `analysis-robust.md`, `reads.log` | the 60 reads (V3 / V3.1 × host-emb / vram × 2.00-4.00 × 3 sets): paired per-document analysis (ratio V3.1 / V3, 95 % bootstrap CI, per category, pooled with JV31 / JX31 only when the sets agree), per-document sums of every read, the headline table, the single-best-document robustness table, the reads' log (the per-row `.rows` files stay on box2 `/data/q27/w252/reads/`) |
| `goldens/`, `select.log`, `dd252-selftest.txt` | kld.json / corpus meta / chain log of the three goldens, the final selection run's log, the dedup index self-test |

Dedup = 13-gram overlap on Qwen3.8 token ids (sampled 1/4 of the windows, windows that occur in >= 6 indexed documents are boilerplate and ignored); index over calib + public + xcorp-v1 + xgap-v1 (90,206 documents, 36.8M windows).
Text documents are rejected at >= 10 % of their windows (or >= 40 windows) found externally / internally; chats at >= 30 % of the windows that end in model-written (scored) tokens.
