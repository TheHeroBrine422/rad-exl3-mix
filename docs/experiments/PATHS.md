# Old paths -> new paths (reorganization of 2026-12-03)

Old paths in LOG / INDEX / BACKLOG entries, ledgers, briefs and worker reports are **not** rewritten; they resolve through this table (directory-level) and
[`../MOVES-2026-12.tsv`](../MOVES-2026-12.tsv) (every moved file, old -> new). Pre-move tree: commit `65fb77dc` / `f208918c` of `main`.

- `local/X` (the `rad-exl3-mix/local` symlink, removed) = `/workspace/rad-local/X`.
- `docs/experiments/LOG.md` = `docs/experiments/log/2026-MM.md` by the entry's month; `git show 65fb77dc:docs/experiments/LOG.md` is the pre-split file (line numbers in briefs refer to it).
- Deployed copies on box2 / iceman (`queue/code/...`): `v3/qad*`, `v3/qadq` -> `tools/qad/<same name>`, `pipeline/` -> `tools/pipeline/`, `eval/golden_pick.py` -> `corpora/pickers/golden_pick.py`.
- Directories not listed here did not move (`data/<topic>`, `paper/`, `docs/design/*.md` current set, ...). Experiment folders: `experiments/<NNN-slug>/` where NNN is the INDEX number.

| old (prefix) | new (prefix) | what |
|---|---|---|
| `cptc` | `experiments/235-cptc-reproduction` | CPTC reference implementation + verification runs (w2xx, 11-19..21): no INDEX row |
| `docs/design/kernel-opts.md` | `docs/design/archive/kernel-opts.md` | superseded / finished: V3 kernel work, 11-07 snapshot (user 12-03) |
| `docs/design/lsa-residency.md` | `docs/side/lsa-residency.md` | side work (LSA), like the decision models: in the project, not part of the EXL3 design set |
| `docs/design/lsa.md` | `docs/side/lsa.md` | side work (LSA), like the decision models: in the project, not part of the EXL3 design set |
| `docs/design/qad-ideas.md` | `docs/design/archive/qad-ideas.md` | superseded / finished: V3.1 ideas list, V3.1 done (user 12-03) |
| `docs/design/qad-v31.md` | `docs/design/archive/qad-v31.md` | superseded / finished: V3.1 done (one-pager) (user 12-03) |
| `docs/design/v2.md` | `docs/design/archive/v2.md` | superseded / finished: V2 released: final (user 12-03) |
| `docs/experiments/ARCHIVE-todo-backlog-2026-12.md` | `docs/archive/ARCHIVE-todo-backlog-2026-12.md` | one-off cleanup extract |
| `docs/ideas` | `docs/archive/ideas` | idea-mining runs (user direction) |
| `docs/model-costs-aa-2026-11-15.md` | `docs/archive/model-costs-aa-2026-11-15.md` | one-off |
| `docs/model-costs-aa-2026-11-20.md` | `docs/archive/model-costs-aa-2026-11-20.md` | one-off (AGENTS.md cites it: rewrite) |
| `docs/plugins` | `docs/archive/radiance-plugin-notes` | NOT empty: radiance plugin notes (exl3i PERF / TWOPASS / A4, qwen35_exl3 PERF / QC-ENTRY)  |
| `docs/research/ideas-runs` | `docs/archive/ideas-runs` | idea-mining runs (user direction) |
| `docs/research/kv-corpus` | `docs/archive/kv-corpus` | user direction; note these are KV-quant literature notes: could stay in research/ |
| `eval/aggscore.py` | `tools/eval/aggscore.py` | KL eval helper |
| `eval/biastest.py` | `tools/eval/biastest.py` | KL eval helper |
| `eval/capstudy.py` | `tools/eval/capstudy.py` | KL eval helper |
| `eval/cmp115.py` | `experiments/074-radiance-1.15-port/cmp115.py` | port parity check |
| `eval/docstat` | `tools/eval/docstat` | per-document readout (rxrun cites it) |
| `eval/ds41` | `corpora/ds41` | DS4.1-F pools (pools-ds41.json, ledger, RULES-pools.md, mkpools41, mkslice41, recipes) |
| `eval/ds41/w212` | `experiments/212-ds41-baseline/w212` | DS4.1-F baseline harness |
| `eval/ds41/w213` | `experiments/212-ds41-baseline` | DS4.1-F worker dir |
| `eval/ds41/w216` | `experiments/237-ds41-kv-port-cleanup` | DS4.1-F KV size / exl3-v3 port logs (w216): no INDEX row |
| `eval/gold2.sh` | `tools/eval/gold2.sh` | KL eval helper |
| `eval/gold27` | `tools/eval/gold27` | golden builders mkgold27 / mkhin27 (rxq docs cite them) |
| `eval/golden_pick.py` | `corpora/pickers/golden_pick.py` | golden picker (README step 3) |
| `eval/night1105` | `experiments/033-yaqa-output-hessians/night1105` | tp2 night scripts (gold3/gold4/tp2night) |
| `eval/pools` | `corpora/pools` | pools + provenance ledger (ledger.jsonl 15.5 MB) |
| `eval/port115.sh` | `experiments/074-radiance-1.15-port/port115.sh` | port parity check |
| `eval/port116` | `experiments/074-radiance-1.15-port/port116` | radiance 1.16 port build / test |
| `eval/posbins.py` | `tools/eval/posbins.py` | KL eval helper |
| `eval/pr362` | `experiments/049-radiance-pr362` | PR #362 A/B |
| `eval/radiance-patches` | `tools/eval/radiance-patches` | radiance KLD-path patches (README step) |
| `eval/ruler` | `tools/eval/ruler` | RULER long-context harness (sets/ 524 MB is untracked: keep outside git) |
| `eval/slices` | `corpora/slices` | slice pickers (excl.py, pickx.py, mkslice27.sh): imported by ~40 files |
| `eval/splicelong.py` | `tools/eval/splicelong.py` | KL eval helper |
| `eval/tpcompare.py` | `tools/eval/tpcompare.py` | KL eval helper |
| `eval/traces` | `tools/eval/traces` | agent32 trace chunking + paired cluster; not a corpus builder |
| `eval/vision182` | `experiments/182-vision-kld-eval` | vision KLD eval |
| `mix` | `tools/mix` | radmix / hproxy / paired / evalq: maintained |
| `mix/calib_slice.py` | `corpora/pickers/calib_slice.py` | calib slice picker (README step 3) |
| `pipeline` | `tools/pipeline` | rxq package + rxrun + hosts + tests; deployed to box2 as queue/code/pipeline |
| `proxy2b/CALIBRATION.md` | `tools/proxy2b/CALIBRATION.md` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/YAQA08.md` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA sketch B on 0.8B |
| `proxy2b/calib1.sh` | `tools/proxy2b/calib1.sh` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/check_score.py` | `tools/proxy2b/check_score.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/chunkcheck.py` | `experiments/033-yaqa-output-hessians/chunkfloor` | #33-26 chunk floor |
| `proxy2b/chunkfloor.py` | `experiments/033-yaqa-output-hessians/chunkfloor` | #33-26 chunk floor |
| `proxy2b/chunkfloor.sh` | `experiments/033-yaqa-output-hessians/chunkfloor` | #33-26 chunk floor |
| `proxy2b/common.py` | `tools/proxy2b/common.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/diag08test.sh` | `tools/proxy2b/diag08test.sh` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/diaghalves.py` | `tools/proxy2b/diaghalves.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/early1k.sh` | `tools/proxy2b/early1k.sh` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/evalq.py` | `tools/proxy2b/evalq.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/exp/d1103` | `experiments/087-sibling-sequential-hessians/d1103` | CPU / 0.8B experiment dir |
| `proxy2b/exp/d1104` | `experiments/089-frozen-code-healing/d1104` | CPU / 0.8B experiment dir |
| `proxy2b/exp/d1105` | `experiments/089-frozen-code-healing/d1105` | CPU / 0.8B experiment dir |
| `proxy2b/exp/d1106` | `experiments/046-a4-worth-building/d1106` | CPU / 0.8B experiment dir |
| `proxy2b/exp/d1107` | `experiments/081-faraway-a1/d1107` | CPU / 0.8B experiment dir |
| `proxy2b/exp/d1108` | `experiments/091-self-calibration` | CPU / 0.8B experiment dir |
| `proxy2b/exp/d1109` | `experiments/092-real-q` | CPU / 0.8B experiment dir |
| `proxy2b/exp/d1110` | `experiments/093-overfit-check-08b` | CPU / 0.8B experiment dir |
| `proxy2b/exp/d1111` | `experiments/101-hin-blend-xcorp` | CPU / 0.8B experiment dir |
| `proxy2b/exp/d1112` | `experiments/107-frac-k-ldlq-drift` | CPU / 0.8B experiment dir |
| `proxy2b/exp/d1113` | `experiments/108-joint-scale-refits` | CPU / 0.8B experiment dir |
| `proxy2b/exp/w01-failloud` | `experiments/246-night-queue-1102/w01-failloud` | night-queue 11-02 worker dir (#246) |
| `proxy2b/exp/w01-genmask` | `experiments/083-hout-genmask` | CPU / 0.8B experiment dir |
| `proxy2b/exp/w01-windows` | `experiments/246-night-queue-1102/w01-windows` | night-queue 11-02 worker dir (#246) |
| `proxy2b/exp/w02-fixedscale` | `experiments/085-fixed-code-scale-refits` | CPU / 0.8B experiment dir |
| `proxy2b/exp/w03-probe` | `experiments/084-hout-gate-up-share/w03-probe` | CPU / 0.8B experiment dir |
| `proxy2b/exp/w03-swiglu-diag` | `experiments/084-hout-gate-up-share/w03-swiglu-diag` | CPU / 0.8B experiment dir |
| `proxy2b/exp/w04-blockgain` | `experiments/246-night-queue-1102/w04-blockgain` | night-queue 11-02 worker dir (#246) |
| `proxy2b/exp/w05-head2s` | `experiments/246-night-queue-1102/w05-head2s` | night-queue 11-02 worker dir (#246) |
| `proxy2b/exp/w05-headgen` | `experiments/246-night-queue-1102/w05-headgen` | night-queue 11-02 worker dir (#246) |
| `proxy2b/exp/w05-lowhead` | `experiments/246-night-queue-1102/w05-lowhead` | night-queue 11-02 worker dir (#246) |
| `proxy2b/exp/w06-heal` | `experiments/089-frozen-code-healing/w06-heal` | CPU / 0.8B experiment dir |
| `proxy2b/exp/w07-denoise` | `experiments/088-activation-denoising` | CPU / 0.8B experiment dir |
| `proxy2b/exp/w07-genh` | `experiments/086-gen-weighted-hessians` | CPU / 0.8B experiment dir |
| `proxy2b/exp/w07-seqsib` | `experiments/087-sibling-sequential-hessians/w07-seqsib` | CPU / 0.8B experiment dir |
| `proxy2b/exp/w08-hprice` | `experiments/246-night-queue-1102/w08-hprice` | night-queue 11-02 worker dir (#246) |
| `proxy2b/exp/w08-searchreplay` | `experiments/246-night-queue-1102/w08-searchreplay` | night-queue 11-02 worker dir (#246) |
| `proxy2b/exp/w09-racing` | `experiments/246-night-queue-1102/w09-racing` | night-queue 11-02 worker dir (#246) |
| `proxy2b/exp/w10-hout-attrib` | `experiments/082-hout-gain-attribution` | CPU / 0.8B experiment dir |
| `proxy2b/exp/w10-longmine` | `experiments/246-night-queue-1102/w10-longmine` | night-queue 11-02 worker dir (#246) |
| `proxy2b/exp/w10-longpos` | `experiments/246-night-queue-1102/w10-longpos` | night-queue 11-02 worker dir (#246) |
| `proxy2b/exp/w103-pad` | `experiments/137-partial-activation-denoising` | CPU / 0.8B experiment dir |
| `proxy2b/exp/w11-review` | `experiments/087-sibling-sequential-hessians/w11-review` | CPU / 0.8B experiment dir |
| `proxy2b/exp/w250-fmt` | `experiments/240-qad-ready-format-fields` | LIVE on branch exp/w250 (not on main yet; rule applies when it is merged) |
| `proxy2b/exp/w79-heal45` | `experiments/089-frozen-code-healing/w79-heal45` | CPU / 0.8B experiment dir |
| `proxy2b/exp/w90-a4heal` | `experiments/089-frozen-code-healing/w90-a4heal` | CPU / 0.8B experiment dir |
| `proxy2b/halves.py` | `tools/proxy2b/halves.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/hcollect.py` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA sketch B on 0.8B |
| `proxy2b/houtstruct.py` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA sketch B on 0.8B |
| `proxy2b/hrun.sh` | `tools/proxy2b/hrun.sh` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/kernvar.sh` | `tools/proxy2b/kernvar.sh` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/ldlq2test.py` | `tools/proxy2b/ldlq2test.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/lencheck.py` | `tools/proxy2b/lencheck.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/mkgold.py` | `tools/proxy2b/mkgold.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/night4070.sh` | `tools/proxy2b/night4070.sh` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/objcheck.py` | `tools/proxy2b/objcheck.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/pathcheck.py` | `tools/proxy2b/pathcheck.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/pcmp.py` | `tools/proxy2b/pcmp.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/prebuild.py` | `tools/proxy2b/prebuild.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/prectest.py` | `tools/proxy2b/prectest.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/prof.py` | `tools/proxy2b/prof.py` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/q1104.sh` | `tools/proxy2b/q1104.sh` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/q2b.sh` | `tools/proxy2b/q2b.sh` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/setup.sh` | `tools/proxy2b/setup.sh` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/setup08.sh` | `tools/proxy2b/setup08.sh` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/shorttest.sh` | `tools/proxy2b/shorttest.sh` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/xofftest.sh` | `tools/proxy2b/xofftest.sh` | 0.8B / 2B proxy harness (imported by sys.path from every proxy2b/exp dir) |
| `proxy2b/yaqa08.py` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA sketch B on 0.8B |
| `proxy2b/yaqa08run.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA sketch B on 0.8B |
| `proxy2b/yaqaB.py` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA sketch B on 0.8B |
| `proxy2b/yaqaBrun.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA sketch B on 0.8B |
| `proxy2b/yaqaFact.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA factor runs |
| `proxy2b/yaqaFact10.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA factor runs |
| `proxy2b/yaqaFact11.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA factor runs |
| `proxy2b/yaqaFact12.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA factor runs |
| `proxy2b/yaqaFact13.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA factor runs |
| `proxy2b/yaqaFact2.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA factor runs |
| `proxy2b/yaqaFact3.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA factor runs |
| `proxy2b/yaqaFact4.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA factor runs |
| `proxy2b/yaqaFact5.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA factor runs |
| `proxy2b/yaqaFact6.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA factor runs |
| `proxy2b/yaqaFact7.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA factor runs |
| `proxy2b/yaqaFact8.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA factor runs |
| `proxy2b/yaqaFact9.sh` | `experiments/033-yaqa-output-hessians/proxy2b` | YAQA factor runs |
| `quantize/amgm.py` | `experiments/245-amgm-scale-diagnostic` | O2 diagnostic (research/quant-sota.md); no INDEX row |
| `quantize/bf16donor.sh` | `tools/quantize/bf16donor.sh` | maintained quantizer wrapper (README run steps) |
| `quantize/check_rowerr.py` | `tools/quantize/check_rowerr.py` | maintained quantizer wrapper (README run steps) |
| `quantize/damptest.py` | `experiments/022-gptq-damping` | GPTQ damping test |
| `quantize/embq.py` | `tools/quantize/embq.py` | maintained quantizer wrapper (README run steps) |
| `quantize/embtable.py` | `tools/quantize/embtable.py` | maintained quantizer wrapper (README run steps) |
| `quantize/embtier-run.sh` | `experiments/032-vocab-tiered-embedding` | vocab-tiered embedding / head |
| `quantize/embtier.py` | `experiments/032-vocab-tiered-embedding` | vocab-tiered embedding / head |
| `quantize/exl3-patches` | `tools/quantize/exl3-patches` | patch series against exllamav3 a3bfbfd0 (AGENTS.md pins it) |
| `quantize/exllamav3-environment.txt` | `tools/quantize/exllamav3-environment.txt` | maintained quantizer wrapper (README run steps) |
| `quantize/exllamav3-quantize-head-memory.patch` | `tools/quantize/exllamav3-quantize-head-memory.patch` | maintained quantizer wrapper (README run steps) |
| `quantize/fitlevels.py` | `tools/quantize/fitlevels.py` | maintained quantizer wrapper (README run steps) |
| `quantize/gaintest.py` | `experiments/039-global-gain-vs-k` | global gain test |
| `quantize/gate0.sh` | `experiments/033-yaqa-output-hessians/gate0` | V2-era gate script |
| `quantize/heads56.sh` | `experiments/005-head-quant-oom` | K5/K6 head OOM fix run |
| `quantize/ourchain.sh` | `tools/quantize/ourchain.sh` | maintained quantizer wrapper (README run steps) |
| `quantize/ourchain2.sh` | `tools/quantize/ourchain2.sh` | maintained quantizer wrapper (README run steps) |
| `quantize/ourconv.sh` | `tools/quantize/ourconv.sh` | maintained quantizer wrapper (README run steps) |
| `quantize/ourq.py` | `tools/quantize/ourq.py` | maintained quantizer wrapper (README run steps) |
| `quantize/qprof.py` | `experiments/037-qtf2-fractional-quantizer` | quantizer speed profiling |
| `quantize/qprof2.py` | `experiments/037-qtf2-fractional-quantizer` | quantizer speed profiling |
| `quantize/qprof3.py` | `experiments/037-qtf2-fractional-quantizer` | quantizer speed profiling |
| `quantize/qtbench.py` | `experiments/037-qtf2-fractional-quantizer` | quantizer speed profiling |
| `quantize/qtcmp.py` | `experiments/037-qtf2-fractional-quantizer` | quantizer speed profiling |
| `quantize/rearrange.sh` | `tools/quantize/rearrange.sh` | maintained quantizer wrapper (README run steps) |
| `quantize/retryhead.sh` | `tools/quantize/retryhead.sh` | maintained quantizer wrapper (README run steps) |
| `quantize/skeleton.py` | `tools/quantize/skeleton.py` | sparse safetensors skeleton copy (utility) |
| `quantize/spysum.py` | `experiments/037-qtf2-fractional-quantizer` | quantizer speed profiling |
| `quantize/vocabtier.py` | `experiments/032-vocab-tiered-embedding` | vocab-tiered embedding / head |
| `quantize/vtchain.sh` | `experiments/032-vocab-tiered-embedding` | vocab-tiered embedding / head |
| `quantize/vtcpu.sh` | `experiments/032-vocab-tiered-embedding` | vocab-tiered embedding / head |
| `quantize/vtguard.py` | `experiments/032-vocab-tiered-embedding` | vocab-tiered embedding / head |
| `quantize/vtmlslice.sh` | `experiments/032-vocab-tiered-embedding` | vocab-tiered embedding / head |
| `quantize/vtrun.sh` | `experiments/032-vocab-tiered-embedding` | vocab-tiered embedding / head |
| `quantize/vtsim.py` | `experiments/032-vocab-tiered-embedding` | vocab-tiered embedding / head |
| `search/abreport.py` | `tools/search/abreport.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/aftercal.sh` | `tools/search/aftercal.sh` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/auto` | `tools/search/auto` | streaming search (README step 6) |
| `search/convplot.py` | `tools/search/convplot.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/convplot3-refresh.sh` | `tools/search/convplot3-refresh.sh` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/convplot3.py` | `tools/search/convplot3.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/convplot4.py` | `tools/search/convplot4.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/diag.py` | `tools/search/diag.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/experimental` | `experiments/019-kfit2-edge-offsets` | kfit2 edge variants |
| `search/frontplot.py` | `tools/search/frontplot.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/gateA.sh` | `tools/search/gateA.sh` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/hdheads.sh` | `tools/search/hdheads.sh` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/kfit.py` | `tools/search/kfit.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/kfit2.py` | `tools/search/kfit2.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/knap.py` | `tools/search/knap.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/lb` | `tools/search/lb` | leaderboard tools |
| `search/mixes` | `tools/search/mixes` | knap-sc4.00 fixture mixes, default input of ~25 scripts |
| `search/mkdesign.py` | `tools/search/mkdesign.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/mkxp.py` | `tools/search/mkxp.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/oursverify.sh` | `tools/search/oursverify.sh` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/perf` | `experiments/161-search-perf-pass` | search perf pass |
| `search/plotcombine.py` | `tools/search/plotcombine.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/pubverify.sh` | `tools/search/pubverify.sh` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/r3after.sh` | `tools/search/r3after.sh` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/r3report.py` | `tools/search/r3report.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/radls.py` | `tools/search/radls.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/refit/README.md` | `tools/search/refit/README.md` | kfit3 (imported by rxq / drivers) |
| `search/refit/diagsum.py` | `tools/search/refit/diagsum.py` | kfit3 (imported by rxq / drivers) |
| `search/refit/kfit3.py` | `tools/search/refit/kfit3.py` | kfit3 (imported by rxq / drivers) |
| `search/refit/rows27.json` | `tools/search/refit/rows27.json` | kfit3 (imported by rxq / drivers) |
| `search/refit/w129` | `experiments/169-pass1-calibration-swaps` | pass-1 calibration swaps |
| `search/refit/w131` | `experiments/171-search-driver-prelaunch-2/w131` |  |
| `search/refit/w133` | `experiments/173-sensitivity-model-kfit3/w133` |  |
| `search/refit/w143` | `experiments/173-sensitivity-model-kfit3/w143` |  |
| `search/refit/w158` | `experiments/173-sensitivity-model-kfit3/w158` |  |
| `search/resume.sh` | `tools/search/resume.sh` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/roundplot.py` | `tools/search/roundplot.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/rr` | `experiments/020-residual-reranker` | residual re-ranker |
| `search/statusplot.py` | `tools/search/statusplot.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/v3` | `tools/search/v3` | driver.py fit.py menu.py moves.py seqrule.py poolrule.py pickstat.py slices.py ... README  |
| `search/v3/RULES-187.md` | `experiments/187-move-prediction/rules` | pre-registered rule file of the experiment |
| `search/v3/RULES-boundary.md` | `experiments/166-v3-search-driver/rules` | pre-registered rule file of the experiment |
| `search/v3/RULES-confirm.md` | `experiments/189-two-stage-accept/rules` | pre-registered rule file of the experiment |
| `search/v3/RULES-cooldown.md` | `experiments/190-cooldown-slices/rules` | pre-registered rule file of the experiment |
| `search/v3/RULES-floor202.md` | `experiments/202-top-band-floor/rules` | pre-registered rule file of the experiment |
| `search/v3/RULES-parts.md` | `experiments/171-search-driver-prelaunch-2/rules` | pre-registered rule file of the experiment |
| `search/v3/RULES-picks.md` | `experiments/203-v3-final-picks/rules` | pre-registered rule file of the experiment |
| `search/v3/RULES-pool.md` | `experiments/188-elite-pool/rules` | pre-registered rule file of the experiment |
| `search/v3/RULES-sizeadj.md` | `experiments/167-search-driver-prelaunch/rules` | pre-registered rule file of the experiment |
| `search/v3/RULES-sizes199.md` | `experiments/199-in-between-sizes/rules` | pre-registered rule file of the experiment |
| `search/v3/RULES-slices195.md` | `experiments/195-slice-program/rules` | pre-registered rule file of the experiment |
| `search/v3/RULES-strata.md` | `experiments/186-persian-doc-and-strata/rules` | pre-registered rule file of the experiment |
| `search/v3/a8172` | `experiments/172-a8-in-the-search` | search-driver experiment dir |
| `search/v3/ab178` | `experiments/178-gdn-ab-quantized/ab178` | search-driver experiment dir |
| `search/v3/ab17802` | `experiments/178-gdn-ab-quantized/ab17802` | search-driver experiment dir |
| `search/v3/ab17803` | `experiments/178-gdn-ab-quantized/ab17803` | search-driver experiment dir |
| `search/v3/alloc193` | `experiments/193-alternative-allocators/alloc193` | search-driver experiment dir |
| `search/v3/alloc193b` | `experiments/193-alternative-allocators/alloc193b` | search-driver experiment dir |
| `search/v3/confirm189` | `experiments/189-two-stage-accept/confirm189` | search-driver experiment dir |
| `search/v3/emb174` | `experiments/174-embedding-options/emb174` | search-driver experiment dir |
| `search/v3/emb17402` | `experiments/174-embedding-options/emb17402` | search-driver experiment dir |
| `search/v3/emb17403` | `experiments/174-embedding-options/emb17403` | search-driver experiment dir |
| `search/v3/floor202` | `experiments/202-top-band-floor/floor202` | search-driver experiment dir |
| `search/v3/inbox192` | `experiments/192-driver-inbox` | search-driver experiment dir |
| `search/v3/picks145` | `experiments/171-search-driver-prelaunch-2/picks145` | search-driver experiment dir |
| `search/v3/picks203` | `experiments/203-v3-final-picks/picks203` | search-driver experiment dir |
| `search/v3/picks203/pack207` | `releases/v3/pack207` | rel207.sh / vd203.sh / pub208.sh: V3 build, verify, public-eval scripts |
| `search/v3/pool188` | `experiments/188-elite-pool/pool188` | search-driver experiment dir |
| `search/v3/ref134` | `experiments/171-search-driver-prelaunch-2/ref134` | search-driver experiment dir |
| `search/v3/rerank187` | `experiments/187-move-prediction/rerank187` | search-driver experiment dir |
| `search/v3/run171` | `experiments/171-search-driver-prelaunch-2/run171` | search-driver experiment dir |
| `search/v3/run183` | `experiments/183-v3-search-restart` | search-driver experiment dir |
| `search/v3/run186w` | `experiments/186-persian-doc-and-strata/run186w` | search-driver experiment dir |
| `search/v3/run190` | `experiments/190-cooldown-slices/run190` | search-driver experiment dir |
| `search/v3/run195` | `experiments/195-slice-program/run195` | search-driver experiment dir |
| `search/v3/spacing` | `experiments/224-k-grid-spacing` | search-driver experiment dir |
| `search/ver1after.sh` | `tools/search/ver1after.sh` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `search/verreport.py` | `tools/search/verreport.py` | search / fit / plot scripts (V2-era run scripts mixed in: split later) |
| `store` | `tools/store` | tensor store (scan / census / assemble) |
| `tools/harrier` | `experiments/238-harrier-embeddings` | w248 harrier-oss-v1 reference: no INDEX row |
| `v1` | `releases/v1` | EXL3-V1: hf/, scripts/, results/ (as run, absolute paths kept) |
| `v2/hf` | `releases/v2/hf` | V2 upload + model card |
| `v2/mixes` | `releases/v2/mixes` | V2 released mix files |
| `v3/bench/a4report.py` | `experiments/046-a4-worth-building/bench` | A4 timing |
| `v3/bench/a4time.sh` | `experiments/046-a4-worth-building/bench` | A4 timing |
| `v3/bench/a4wait.sh` | `experiments/046-a4-worth-building/bench` | A4 timing |
| `v3/bench/cb208` | `experiments/236-codebook-alu-bench` | w208 codebook ALU bench (not INDEX #208 = public eval): no INDEX row |
| `v3/bench/data` | `data/bench-misc` | bench data inside the code tree (speedcal, w124) |
| `v3/bench/decode176` | `experiments/176-decode-speed-table/decode176` | kernel bench experiment dir |
| `v3/bench/decode17602` | `experiments/176-decode-speed-table/decode17602` | kernel bench experiment dir |
| `v3/bench/gemmbench.cpp` | `experiments/028-int8-int4-gemm` | GEMM microbenchmarks (tlgemm.hip is pushed to iceman by rad-local/bin/tlg.sh) |
| `v3/bench/igemm.hip` | `experiments/028-int8-int4-gemm` | GEMM microbenchmarks (tlgemm.hip is pushed to iceman by rad-local/bin/tlg.sh) |
| `v3/bench/iqrcmp` | `experiments/175-kernel-profiling-pass/iqrcmp` | op-by-op profile vs IQR-V4 |
| `v3/bench/k175` | `experiments/175-kernel-profiling-pass/k175` | kernel bench experiment dir |
| `v3/bench/mad177` | `experiments/177-hash-codebook-revisited/mad177` | mad bench |
| `v3/bench/mad17702` | `experiments/177-hash-codebook-revisited/mad17702` | mad bench |
| `v3/bench/ntbench.cpp` | `experiments/028-int8-int4-gemm` | GEMM microbenchmarks (tlgemm.hip is pushed to iceman by rad-local/bin/tlg.sh) |
| `v3/bench/pf184` | `experiments/184-prefill-gemm-pass/pf184` | kernel bench experiment dir |
| `v3/bench/prefill-experiments-shdec-pnpw.patch` | `experiments/184-prefill-gemm-pass/bench` | prefill patch |
| `v3/bench/speedcal.sh` | `experiments/045-knap4-real-options/speedcal` | speed calibration for knap4 |
| `v3/bench/step179` | `experiments/179-whole-step-decode-pass` | kernel bench experiment dir |
| `v3/bench/tlgemm.hip` | `experiments/028-int8-int4-gemm` | GEMM microbenchmarks (tlgemm.hip is pushed to iceman by rad-local/bin/tlg.sh) |
| `v3/bench/w253` | `experiments/242-oot-equivalence` | w253 oot vs ours equivalence + speed (12-03): no INDEX row |
| `v3/bench/w256` | `experiments/243-oot-performance-pass` | w256 LIVE (forks/radiance-exl3-oot): no INDEX row |
| `v3/bench/wmmabench.hip` | `experiments/028-int8-int4-gemm` | GEMM microbenchmarks (tlgemm.hip is pushed to iceman by rad-local/bin/tlg.sh) |
| `v3/bench/wmmagrp.hip` | `experiments/028-int8-int4-gemm` | GEMM microbenchmarks (tlgemm.hip is pushed to iceman by rad-local/bin/tlg.sh) |
| `v3/df2` | `experiments/180-dflash2-and-vision/df2` | #180 |
| `v3/df2rr` | `experiments/180-dflash2-and-vision/df2rr` | #180-02 |
| `v3/e1b` | `experiments/026-activation-quant-cost` | A8 / A4 activation-quant cost; e1b/data/aq*.jsonl is read by pipeline/config/v3.toml [knap |
| `v3/e3` | `tools/e3` | e3.py, trellis*.py, viterbi*.c, runq.sh, sweeps: the CPU trellis proxy toolkit (v3/e3 on s |
| `v3/e3/a1` | `experiments/081-faraway-a1/a1` | CPU trellis-proxy experiment dir |
| `v3/e3/a4` | `experiments/046-a4-worth-building/a4` | CPU trellis-proxy experiment dir |
| `v3/e3/actblk` | `experiments/103-down-proj-act-order` | CPU trellis-proxy experiment dir |
| `v3/e3/cd` | `experiments/077-tile-cd/cd` | CPU trellis-proxy experiment dir |
| `v3/e3/chain` | `experiments/102-chained-tail-biting` | CPU trellis-proxy experiment dir |
| `v3/e3/damp3` | `experiments/038-damping-vs-k/damp3` | CPU trellis-proxy experiment dir |
| `v3/e3/data` | `data/e3-sweeps` | sweep data inside the code tree (25 files) |
| `v3/e3/e10` | `experiments/244-e10-dead-unit-census` | E10 census (null); no INDEX row |
| `v3/e3/emb` | `experiments/035-trellis-embedding` | CPU trellis-proxy experiment dir |
| `v3/e3/emb2` | `experiments/119-emb-head-representation-study` | CPU trellis-proxy experiment dir |
| `v3/e3/exl3cb` | `tools/e3/exl3cb` | quantizer kernels / side extensions built at run time by rxq / rxrun (pipeline docs stage  |
| `v3/e3/exl3frac` | `tools/e3/exl3frac` | quantizer kernels / side extensions built at run time by rxq / rxrun (pipeline docs stage  |
| `v3/e3/exl3frac2` | `tools/e3/exl3frac2` | quantizer kernels / side extensions built at run time by rxq / rxrun (pipeline docs stage  |
| `v3/e3/exl3hash` | `tools/e3/exl3hash` | quantizer kernels / side extensions built at run time by rxq / rxrun (pipeline docs stage  |
| `v3/e3/exl3int5` | `tools/e3/exl3int5` | quantizer kernels / side extensions built at run time by rxq / rxrun (pipeline docs stage  |
| `v3/e3/hash177` | `experiments/177-hash-codebook-revisited/hash177` | CPU trellis-proxy experiment dir |
| `v3/e3/osr` | `experiments/048-output-scales-upstream-rule` | CPU trellis-proxy experiment dir |
| `v3/e3/settle` | `tools/e3/settle` | settle.py / settleq.py / plan.py / report.py / gain-table.json / README = the w43 CPU-prox |
| `v3/e3/settle/CD27.md` | `experiments/077-tile-cd/CD27.md` | tile CD at 27B |
| `v3/e3/settle/data` | `data/e3-settle` | 6,332 raw per-job files (30 MB) inside the code tree; w64 dir is gitignored (tar.gz kept) |
| `v3/e3/settle/r14` | `experiments/038-damping-vs-k/r14` | r94 rerun data |
| `v3/e3/settle/reval` | `experiments/039-global-gain-vs-k/reval` | w46 re-validation |
| `v3/e3/settle/reval.md` | `experiments/039-global-gain-vs-k/reval` | w46 re-validation (several numbers: #39, #90-02, #100, #106) |
| `v3/e3/settle/w100` | `experiments/132-sub1-hygiene/w100` | worker code / data in the settle folder |
| `v3/e3/settle/w100.md` | `experiments/132-sub1-hygiene/w100` | worker report in the settle folder |
| `v3/e3/settle/w101` | `experiments/130-p16-output-row-interleave/w101` | worker code / data in the settle folder |
| `v3/e3/settle/w101.md` | `experiments/130-p16-output-row-interleave/w101` | worker report in the settle folder |
| `v3/e3/settle/w102` | `experiments/136-prefreeze-long-tail/w102` | worker code / data in the settle folder |
| `v3/e3/settle/w102.md` | `experiments/136-prefreeze-long-tail/w102` | worker report in the settle folder |
| `v3/e3/settle/w105` | `experiments/143-local-ladder-runner/w105` | worker code / data in the settle folder |
| `v3/e3/settle/w105.md` | `experiments/143-local-ladder-runner/w105` | worker report in the settle folder |
| `v3/e3/settle/w106` | `experiments/140-c9-at-low-k/w106` | worker code / data in the settle folder |
| `v3/e3/settle/w106.md` | `experiments/140-c9-at-low-k/w106` | worker report in the settle folder |
| `v3/e3/settle/w107` | `experiments/141-sub1-followups/w107` | worker code / data in the settle folder |
| `v3/e3/settle/w107.md` | `experiments/141-sub1-followups/w107` | worker report in the settle folder |
| `v3/e3/settle/w109` | `experiments/144-swj-level-pass-speed/w109` | worker code / data in the settle folder |
| `v3/e3/settle/w109.md` | `experiments/144-swj-level-pass-speed/w109` | worker report in the settle folder |
| `v3/e3/settle/w110` | `experiments/145-c9-swj-at-sub1-27b/w110` | worker code / data in the settle folder |
| `v3/e3/settle/w110.md` | `experiments/145-c9-swj-at-sub1-27b/w110` | worker report in the settle folder |
| `v3/e3/settle/w111` | `experiments/146-p16-followup/w111` | worker code / data in the settle folder |
| `v3/e3/settle/w111.md` | `experiments/146-p16-followup/w111` | worker report in the settle folder |
| `v3/e3/settle/w113` | `experiments/148-p16-tp/w113` | worker code / data in the settle folder |
| `v3/e3/settle/w113.md` | `experiments/148-p16-tp/w113` | worker report in the settle folder |
| `v3/e3/settle/w114` | `experiments/149-c9-eclip-below-k1/w114` | worker code / data in the settle folder |
| `v3/e3/settle/w114.md` | `experiments/149-c9-eclip-below-k1/w114` | worker report in the settle folder |
| `v3/e3/settle/w115` | `experiments/152-re-ldlq-after-refit/w115` | worker code / data in the settle folder |
| `v3/e3/settle/w115.md` | `experiments/152-re-ldlq-after-refit/w115` | worker report in the settle folder |
| `v3/e3/settle/w128` | `experiments/168-swj-memory-faults/w128` | worker code / data in the settle folder |
| `v3/e3/settle/w128.md` | `experiments/168-swj-memory-faults/w128` | worker report in the settle folder |
| `v3/e3/settle/w64` | `experiments/109-per-rate-int8-factor/w64` | worker code / data in the settle folder |
| `v3/e3/settle/w64.md` | `experiments/109-per-rate-int8-factor/w64` | worker report in the settle folder |
| `v3/e3/settle/w71` | `experiments/113-beam-trellis-2e20/w71` | worker code / data in the settle folder |
| `v3/e3/settle/w71.md` | `experiments/113-beam-trellis-2e20/w71` | worker report in the settle folder |
| `v3/e3/settle/w75` | `experiments/112-c9-gain-refit-writers/w75` | worker code / data in the settle folder |
| `v3/e3/settle/w75.md` | `experiments/112-c9-gain-refit-writers/w75` | worker report in the settle folder |
| `v3/e3/settle/w77` | `experiments/114-damping-per-level-family/w77` | worker code / data in the settle folder |
| `v3/e3/settle/w77.md` | `experiments/114-damping-per-level-family/w77` | worker report in the settle folder |
| `v3/e3/settle/w79` | `experiments/114-damping-per-level-family/w79` | worker code / data in the settle folder |
| `v3/e3/settle/w79.md` | `experiments/114-damping-per-level-family/w79` | worker report in the settle folder |
| `v3/e3/settle/w82` | `experiments/117-residual-block-permutation/w82` | worker code / data in the settle folder |
| `v3/e3/settle/w82.md` | `experiments/117-residual-block-permutation/w82` | worker report in the settle folder |
| `v3/e3/settle/w84` | `experiments/117-residual-block-permutation/w84` | worker code / data in the settle folder |
| `v3/e3/settle/w84.md` | `experiments/117-residual-block-permutation/w84` | worker report in the settle folder |
| `v3/e3/settle/w87` | `experiments/114-damping-per-level-family/w87` | worker code / data in the settle folder |
| `v3/e3/settle/w87.md` | `experiments/114-damping-per-level-family/w87` | worker report in the settle folder |
| `v3/e3/settle/w91` | `experiments/120-massive-channel-3994/w91` | worker code / data in the settle folder |
| `v3/e3/settle/w91.md` | `experiments/120-massive-channel-3994/w91` | worker report in the settle folder |
| `v3/e3/settle/w92` | `experiments/122-full-stack-pass1-level/w92` | worker code / data in the settle folder |
| `v3/e3/settle/w92.md` | `experiments/122-full-stack-pass1-level/w92` | worker report in the settle folder |
| `v3/e3/settle/w93` | `experiments/123-ladder-input-integrity/w93` | worker code / data in the settle folder |
| `v3/e3/settle/w93.md` | `experiments/123-ladder-input-integrity/w93` | worker report in the settle folder |
| `v3/e3/settle/w95` | `experiments/126-one-codebook-i8/w95` | worker code / data in the settle folder |
| `v3/e3/settle/w95.md` | `experiments/126-one-codebook-i8/w95` | worker report in the settle folder |
| `v3/e3/settle/w98` | `experiments/138-scale-polish/w98` | worker code / data in the settle folder |
| `v3/e3/settle/w98.md` | `experiments/138-scale-polish/w98` | worker report in the settle folder |
| `v3/e3/settle/w99` | `experiments/128-hout-in-mixed-k/w99` | worker code / data in the settle folder |
| `v3/e3/settle/w99.md` | `experiments/128-hout-in-mixed-k/w99` | worker report in the settle folder |
| `v3/e3/sub1` | `experiments/090-sub1-k-curves/sub1` | CPU trellis-proxy experiment dir |
| `v3/e3/tilecd` | `tools/e3/tilecd` | quantizer kernels / side extensions built at run time by rxq / rxrun (pipeline docs stage  |
| `v3/heph235` | `experiments/226-heph-vs-mad` | HEPH vs mad |
| `v3/hf` | `releases/v3/hf` | V3 model card draft |
| `v3/infer` | `experiments/059-exl3i-encoding-and-serving` | exl3i oracle / kernels / plugcheck |
| `v3/levels` | `tools/levels` | ladder drivers (levels.sh, ladder2.sh, chains, queues): referenced by rxq / rxrun docs and |
| `v3/levels/mad` | `experiments/177-hash-codebook-revisited/levels-mad` | mad ladder RULES-17703 / stage B |
| `v3/levels/reprice` | `tools/knapsack/reprice` | knap5.py = the solver pipeline/config [knap] points at (../levels/reprice/knap5.py) |
| `v3/levels/reprice.md` | `experiments/118-knapsack-pricing-adopted` | w58 re-pricing report |
| `v3/nf` | `tools/knapsack/nf` | knap3 / knap4 solver, nf kernels; pipeline [knap] paths are relative to this dir |
| `v3/qad` | `tools/qad/qad` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qad181` | `tools/qad/qad181` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qad191` | `tools/qad/qad191` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qad196` | `tools/qad/qad196` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qad198` | `experiments/198-qad-soup` | QAD experiment dir (no sibling imports out of it; imports tools/qad) |
| `v3/qad200` | `tools/qad/qad200` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qad214` | `tools/qad/qad214` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qad217` | `tools/qad/qad217` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qad218` | `experiments/225-code-update-probe` | QAD experiment dir (no sibling imports out of it; imports tools/qad) |
| `v3/qad220` | `tools/qad/qad220` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qad220/w239` | `experiments/233-finals-plan-change/qad220-w239` | worker analysis scripts inside the trainer dir |
| `v3/qad220/w242` | `experiments/229-finals-oom-diagnosis/qad220-w242` | worker analysis scripts inside the trainer dir |
| `v3/qad220/w243` | `experiments/230-fin30-growth-wall/qad220-w243` | worker analysis scripts inside the trainer dir |
| `v3/qad220/w245` | `experiments/232-fin25-backward-wall/qad220-w245` | worker analysis scripts inside the trainer dir |
| `v3/qad220/w247` | `experiments/234-finals-deep-window-gates/qad220-w247` | worker analysis scripts inside the trainer dir |
| `v3/qad221` | `tools/qad/qad221` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qad223` | `tools/qad/qad223` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qad224` | `experiments/215-value-remap-probe` | QAD experiment dir (no sibling imports out of it; imports tools/qad) |
| `v3/qad225` | `tools/qad/qad225` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qad226` | `tools/qad/qad226` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qad228` | `experiments/216-qad-continuation-arms` | QAD experiment dir (no sibling imports out of it; imports tools/qad) |
| `v3/qad230` | `experiments/220-teacher-data-sets` | QAD experiment dir (no sibling imports out of it; imports tools/qad) |
| `v3/qad231` | `tools/qad/qad231` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qad232` | `experiments/221-v31-finals-goldens` | QAD experiment dir (no sibling imports out of it; imports tools/qad) |
| `v3/qad233` | `experiments/233-finals-plan-change/qad233` | QAD experiment dir (no sibling imports out of it; imports tools/qad) |
| `v3/qad234` | `experiments/234-finals-deep-window-gates/qad234` | finals deep-window gate scripts (untracked on main: ship234.sh, trellis234.py; committed i |
| `v3/qad236` | `experiments/227-v31-finals` | QAD experiment dir (no sibling imports out of it; imports tools/qad) |
| `v3/qad246` | `experiments/233-finals-plan-change/qad246` | plan246 planner / checks (merged from exp/qad246-plan) |
| `v3/qad252` | `experiments/241-jn-read-sets` | w252 JN report-only read sets: no INDEX row |
| `v3/qadq` | `tools/qad/qadq` | QAD code lineage: sibling imports (sys.path ".." qadNNN) + deployed to box2 / iceman as qu |
| `v3/qadq/v31rel` | `releases/v3.1` | V3.1 build / publish / VRAM / README scripts (build31, pub31, up31, vram31, HF README copy |
| `v3/sib27` | `experiments/087-sibling-sequential-hessians/sib27` | 27B #87 pipeline (rxq.sibmom is its port) |
| `v3/w241` | `experiments/228-frankenmerge` | frankenmerge tools |
| `v3/yaqa` | `experiments/033-yaqa-output-hessians/yaqa` | YAQA output-Hessian collection / gates / head sims (remaining top-level files) |
| `v3/yaqa/ASYM27.md` | `experiments/105-writers-asym-27b/yaqa-top` | YAQA-tree top-level note / script |
| `v3/yaqa/H27.md` | `experiments/033-yaqa-output-hessians/yaqa-top` | YAQA-tree top-level note / script |
| `v3/yaqa/HEADWM.md` | `experiments/154-head-e1/yaqa-top` | YAQA-tree top-level note / script |
| `v3/yaqa/SWJ27.md` | `experiments/104-swj-27b/yaqa-top` | YAQA-tree top-level note / script |
| `v3/yaqa/asym27` | `experiments/105-writers-asym-27b/yaqa-asym27` | YAQA-tree sub-experiment |
| `v3/yaqa/data` | `data/yaqa-27b` | 406 files inside the code tree |
| `v3/yaqa/hconv` | `experiments/033-yaqa-output-hessians/yaqa-hconv` | YAQA-tree sub-experiment |
| `v3/yaqa/headwm.sh` | `experiments/154-head-e1/yaqa-top` | YAQA-tree top-level note / script |
| `v3/yaqa/hf` | `releases/datasets/hout-hessians` | H_out Hessian HF dataset upload (unpack.py, upload_hout.py) |
| `v3/yaqa/swap27.sh` | `experiments/105-writers-asym-27b/yaqa-top` | YAQA-tree top-level note / script |
| `v3/yaqa/swap27k.sh` | `experiments/105-writers-asym-27b/yaqa-top` | YAQA-tree top-level note / script |
| `v3/yaqa/swj27` | `experiments/104-swj-27b/yaqa-swj27` | YAQA-tree sub-experiment |
| `v3/yaqa/verify27` | `experiments/104-swj-27b/yaqa-verify27` | YAQA-tree sub-experiment |
| `v3/yaqa/w119` | `experiments/154-head-e1/yaqa-w119` | YAQA-tree sub-experiment |
| `v3/yaqa/w122` | `experiments/162-head-donor-build/yaqa-w122` | YAQA-tree sub-experiment |
| `v3/yaqa/w140` | `experiments/162-head-donor-build/yaqa-w140` | YAQA-tree sub-experiment |
| `v3/yaqa/w146` | `experiments/162-head-donor-build/yaqa-w146` | YAQA-tree sub-experiment |
| `v3/yaqa/w90` | `experiments/090-sub1-k-curves/yaqa-w90` | YAQA-tree sub-experiment |
| `v3/yaqa/w94` | `experiments/124-head-inputs-at-scored-positions/yaqa-w94` | YAQA-tree sub-experiment |
| `v3/yaqa/w96` | `experiments/127-head-fisher-slab-plans-empirical/yaqa-w96` | YAQA-tree sub-experiment |
| `xcorp` | `corpora/xcorp` | xcorp builders |
| `xcorp/audit_classify.py` | `corpora/audit/audit_classify.py` | pass-1 audit tools (#231; merged from exp/audit-pass1) |
| `xcorp/audit_inventory.py` | `corpora/audit/audit_inventory.py` | pass-1 audit tools (#231; merged from exp/audit-pass1) |
| `xcorp/audit_inventory_dedupe.py` | `corpora/audit/audit_inventory_dedupe.py` | pass-1 audit tools (#231; merged from exp/audit-pass1) |
| `xcorp/audit_review.py` | `corpora/audit/audit_review.py` | pass-1 audit tools (#231; merged from exp/audit-pass1) |
| `xcorp/audit_view.py` | `corpora/audit/audit_view.py` | pass-1 audit tools (#231; merged from exp/audit-pass1) |
| `xcorp/card_embed.py` | `corpora/audit/card_embed.py` | pass-1 audit tools (#231; merged from exp/audit-pass1) |
| `xcorp/dedupcheck.py` | `corpora/audit/dedupcheck.py` | pass-1 audit tools (#231; merged from exp/audit-pass1) |
| `xcorp/hindsight_pick.py` | `corpora/audit/hindsight_pick.py` | pass-1 audit tools (#231; merged from exp/audit-pass1) |
| `xcorp/rawref_stats.py` | `corpora/audit/rawref_stats.py` | pass-1 audit tools (#231; merged from exp/audit-pass1) |
| `xgap` | `corpora/xgap` | xgap builders |
