# Docs

| path | what | state |
|---|---|---|
| [`ROADMAP.md`](ROADMAP.md) | plans by release (V3, V3 extras, V4 = QAD and after), research method and infrastructure, data | current |
| [`design/v3.md`](design/v3.md) | the EXL3-V3 design: int8 / int4 compute, ladder and codebooks, quantizer stack, production pipeline, embedding, head, solver, search, order of work | current (2026-11-07), open decisions marked **[decide]** |
| [`design/v4.md`](design/v4.md) | EXL3-V4 candidate experiments (draft, 12-02): PTQ candidates from KL-IQR V2, PR #758, backlog, finals lessons; QAD-ready format fields; test protocol |
| [`design/quantizer-native.md`](design/quantizer-native.md) | native fused EXL3-V3 quantizer in radiance libquant: what exists, what our format needs, open questions, staged plan | planning draft (2026-11-20) |
| [`design/dsv4.1f.md`](design/dsv4.1f.md) | DeepSeek-V4.1-Flash-1017 in EXL3-V3: scope, parameter / decode-read inventory, the four quantization targets, offload model, routed-expert codebook frontier, encoder plan | draft (2026-11-20) |
| [`design/eval-data.md`](design/eval-data.md) | V3's evaluation and statistics data: roles of calib / xcorp / own traces / RULER, goldens, self-generated text, xcorp as a statistics source | current (2026-11-07) |
| [`design/archive/`](design/archive/) | finished or superseded design docs: `v2.md` (how EXL3-V2 was made, V2 released), `qad-v31.md` + `qad-ideas.md` (V3.1 QAD, done), `kernel-opts.md` (V3 kernel work, 11-07 snapshot) | archived 2026-12-03 |
| [`side/`](side/) | side work in the project that is not part of the EXL3 design set: `lsa.md` (D-LSA, latent sparse attention in radiance: brief; both packages built on branches, not integrated, 2026-11-06), `lsa-residency.md` (D-LSA on radiance's window residency, #412: host / emulator tests only, 2026-11-07) | side work |
| [`experiments/`](experiments/) | every experiment and measured piece of work: `INDEX.md` (numbered, status, `folder` column → `experiments/<NNN-slug>/`), `log/2026-MM.md` (append-only entries, one file per month), `BACKLOG.md`; conventions in its README | current |
| [`research/`](research/) | literature briefs: PTQ state of the art, mix allocation, RCO, NVIDIA Model Optimizer overlap (`modelopt.md`, 2026-11-03), IQR-V4 (`iqr-v4.md`, 2026-11-04), MACaQ (`macaq.md`, 2026-11-11), the ideas passes (`archive/ideas-runs/`) | snapshots (2026-10-29/30), each with a status header saying what became of its recommendations |
  - `research/cptc.md` — CPTC (Amazon, 2611.22019): 16-state trellis, 64-byte table decode; ~2× lower DKL than the QTIP/HYB codebook on 27B (their run); reimplementation plan
  - `research/deepseek41-pr266.md` — bakon's DeepSeek-V4.1 radiance PR #266: what exists in the WIP branch, IQR's 1017 ladder result, and what our calibration dataset provides (2026-11-19)
| [`archive/`](archive/) | `ideas/` (LLM-generated research-idea passes, one folder per pass; **untested**, status of anything tried is in `experiments/`), `ideas-runs/` (raw reports of the four ideas passes, 11-02 → 11-08), `kv-corpus/` (KV-quant literature notes), `radiance-plugin-notes/` (copied 11-17 from the pre-prune release snapshot), `model-costs-aa-*.md`, `ARCHIVE-todo-backlog-2026-12.md` | archive |

Related code (2026-11-07): `tools/pipeline/` (the production quantizer pipeline, package `rxq`, merged in from its side repo; its
`config/v3.toml` pins the V3 freeze settings with their evidence from `experiments/`) and `rad-quant-at-home` (the
job system for donated compute that runs the ladder's per-tensor jobs). This repository stays the research record.

Paths: the repository was reorganized on 2026-12-03 (`tools/`, `experiments/`, `releases/`, `corpora/`); old paths in LOG / INDEX / briefs resolve through [`MOVES-2026-12.tsv`](MOVES-2026-12.tsv) (old → new, one row per file) and [`experiments/PATHS.md`](experiments/PATHS.md) (directory-level summary; `local/X` = `/workspace/rad-local/X`).
- `notes/qad-handoff.md` — QAD on EXL3-V3 quants: V3.1 recipe, code, pitfalls, MoE plan (handoff for keptn, 12-05); `notes/gradient-sensitivity-handoff.md` — gradient sensitivity handoff
