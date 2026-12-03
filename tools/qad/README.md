# tools/qad — the QAD code lineage

The trainers and the global queue, kept together with their names and relative positions because they import each other (`sys.path` `..` / `qadNNN`) and are
deployed as `QROOT/code/tools/qad/<name>` on box2 and iceman (before the reorg: `QROOT/code/v3/<name>`).

| dir | what |
|---|---|
| `qad/` | #165 scale-only QAD pilot (`qad.py`, `qmodel.py`, `healeval.py`) |
| `qad181/` `qad191/` `qad196/` `qad200/` | scale-up and noise / soup trainers (#181, #191, #196, #200) |
| `qad214/` `qad217/` `qad220/` | the V3.1 trainer lineage: `qad220/qad220.py` is the trainer the queue runs; `qad217/` the xgap judge readers |
| `qad221/` `qad223/` `qad225/` `qad226/` `qad231/` | readouts, int8 A8 trainer parts, deep plans, plan231 |
| `qadq/` | the queue: `qq.py`, `qenv.sh` (per-machine paths; `HERE=$CODE/tools/qad/qadq`), `qrun.sh`, `qcard.sh`, `deploy.sh` |

Deploy rule (box2 `/data/q27/queue/code`, iceman `/data/queue/code`): module paths became `v3/qad*`, `v3/qadq` → `tools/qad/<same name>`, `pipeline/` → `tools/pipeline/`,
`eval/golden_pick.py` → `corpora/pickers/golden_pick.py`. Experiment folders that only *use* the trainers are in `../../experiments/` (e.g. `233-finals-plan-change/qad233`).
