# w261 -- kernel performance pass 2 on box2's R9700s (keptn's oot EXL3 plugins, `radiance-exl3-oot`)

Report: `rad-local/workers/out/w261.md` (private; headline first). Raw results: `data/w261/` -- `res/` e2e speed rows (jsonl, power /
clock samples, server budget lines), `matrix.md` (all rows as tables), `prof/` per-unit profile windows, `bench/` (box2) and
`bench-dad1/` kernel benches, `scores/i8v-kl-summary.json` (INT8 VERIFY KL: pooled / quarter slices, no per-document data).

Machines: box2 cards 2 / 3 (R9700, 210 W cap; locks `/data/q27/locks/card<N>.lock`; work dir `/data/q27/w261`; stock radiance 2.4.1 SDK
`/data/w253/sdk`), dad1 (RX 9070 XT; `/data/w261`; scripts in `dad1/`). Builds: `home-NAME` = `install.sh` build of a synced tree
(`build-main.sh`) or `home-main` / `BASEHOME` with exl3i.so swapped (`bvar.sh`).

| file | what |
|---|---|
| `sync.sh NAME [REV\|WT]`, `put.sh FILE..` | the oot tree (`OOT=` picks the worktree) / harness files -> box2 |
| `build-main.sh`, `bvar.sh NAME [k\|kq] [-D flags]`, `gputest.sh`, `hosttest.sh`, `verify.sh` | full build; exl3i-only variant; GPU + host ctests; host-only build + tests; `tools/verify_oot.sh` + chain audit + GPU ctests + test_ks / test_aq (libr4d) / test_rerank |
| `bsrv.sh`, `bench61.py`, `runspeed.sh LIST`, `mkmatrix.py`, `phases.sh` | one e2e speed row (server + client under the card locks; `PROF=1` = profile-ops), the client (units `CTX[:RUNS[:WARM]]`, prefill rate on decode units), list runner, list generator, list groups in order |
| `sum61.py BUILD..`, `mkreport.py` | pull finished rows, tables per (file, TP) with ratios; rewrite the report's matrix section |
| `mkprof.py`, `profwin.py`, `profshow.py TAG [TAG2] --shapes` | profile rows; cut radiance's cumulative per-op tables into per-unit prefill / decode windows; print them |
| `score.sh`, `runlist.sh LIST`, `cmpJ.py`, `i8kl.sh` | one `--kld-ref` read (MBT 64 / 128 = through the verify kernels; env passes `EXL3I_INT8_VERIFY`); list runner; paired comparison on scored rows; all INT8 VERIFY pairs |
| `bench.sh`, `moebench.sh`, `bcmp.py`, `i8bench.sh`, `i8cmp.py`, `xbench.sh`, `xbench2.sh`, `xsum.py`, `pullbench.sh` | `bench_twopass` / `test_moe --bench` of builds, interleaved; comparisons; INT8 VERIFY per-K sweep; cross-model shapes (`--dims`) sweeps and their summary |
| `qrun.sh`, `qadd.sh` | the restartable job queue on box2 and its appender |
| `gitpick.py`, `reword.py` | stage selected hunks (commit splitting); the PR branch's subject rewording (`git filter-branch --msg-filter`) |
| `dl.sh`, `dl2.sh`, `mkctx.py`, `prompts/` | public HF files (6.00 host-emb, Gemma-4-26B-A4B, keptn's dense quants); long prompts; short TTFT prompts |
| `list-*.txt` | the lists as run (b* baseline matrix, p* profiles, i8e INT8 VERIFY e2e, kld-* KL reads, g1 Gemma A/B, g55 gemmd A/B, pr / prf PR A/B, x* cross-model) |
| `*-experiment.patch`, `ks256.py` | measured, not adopted: ROW1 (one-row slab at 65..128 rows), A8 decode fetch-ahead, KS to 256 rows |
| `i8v-kl-table.md` | the INT8 VERIFY KL table as generated |

Rerun one comparison: `./sync.sh X REV && ssh box2 'cd /data/q27/w261 && ./bvar.sh X k && CARD=3 ./bench.sh T 2 "main X" --rate 2
--modes a8 --m 1,8,64,2048 --cold'`, then `./pullbench.sh && python3 bcmp.py T main X`. One e2e A/B: write a list with
`mkmatrix.py PASS CARD TP FILES BUILDS TYPES`, `./put.sh` it, `./qadd.sh './runspeed.sh LIST'`, then `python3 sum61.py BUILDS`.
