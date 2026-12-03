# w256 — performance pass on keptn's oot EXL3-V3 kernels (`radiance-exl3-oot`, branch `hero/performance-optimizations`)

Report: `rad-local/workers/out/w256.md` (private; headline first). Raw results: `data/w256/` (`bench/` bench_twopass outputs,
`scores/` KLD summaries (the per-position `.rows` stay on dad1 / the VM: `*.rows` is git-ignored), `res/` e2e speed rows,
`prof/` --profile-ops logs (gzip; `gunzip -k` before `profsum.py`), `golden-jc228/` the full jc228 golden's gen mask + doc table
(w256c's JV31-sized reads, `cmpJ.py`)).

Machine: dad1 (RX 9070 XT gfx1201, ROCm 10.1, `/root/card0.lock`, work dir `/data/w256`). Stock radiance 2.4.1 SDK, the
release files, the golden slice and the prompts are w253's (`/data/w253`, linked). Builds: `home-NAME` = keptn's main's full
install (`home-main`, `build-main.sh`) with exl3i.so (and the arch plugins with `kq`) swapped in by `bvar.sh`.

| file | what |
|---|---|
| `sync.sh NAME [REV\|WT]` | git archive of the oot repo (a revision, or the working tree) -> dad1 `/data/w256/src-NAME` |
| `build-main.sh NAME`, `bvar.sh NAME [kq]` | full install.sh build -> `home-NAME`; exl3i (+ qwen35_exl3 with `kq`) rebuilt into a copy of home-main |
| `gputest.sh NAME` | the repo's `ctest -L gpu` and `ctest -L host` of `build-NAME` |
| `bench.sh TAG ROUNDS "N1 N2" ARGS` | the repo's `bench_twopass` per build, interleaved rounds -> `bench/TAG-NAME-rR.txt`; `bcmp.py TAG BASE VAR..` compares (per shape / M, layer means, output digests `=` same bits) |
| `score.sh BUILD NAME RAD EMB [MBT] [GOLDEN]`, `runlist.sh LIST` | one `--kld-ref` read (w253's settings); MBT 64 / 128 = the KLD through the verify kernels (T 64 / 128 rows a launch; the engine refuses < 64) |
| `cmp.py` (w253's) | equivalence of two rows files on scored (gen-mask) positions: abs / rel, paired per-document bootstrap CI, per-row max |
| `mksub.py SRC DST STEP [OFF]` | a golden cut (second slice: jc228 every 4th document from offset 2) |
| `bsrv.sh`, `bench53.py`, `regress53.py`, `runspeed.sh LIST`, `runreg.sh B..` | w253's e2e server + client; row types A (prefill 2k/8k/16k, decode b1 ctx 0 / 8k), B (batches 4 / 8), C (short prompts ~180 / ~320 tokens), D/E (decode b1 only), F (batches 12 / 16, DFlash2) |
| `sumspeed.py B1 B2..` | pulls finished rows, prints the per-file / DFlash2 tables with ratios vs the first build (and client TTFT) |
| `profsum.py LOG [LOG2]` | `--profile-ops` last table by op kind and exl3i_dense shape |
| `rpk.py DB` | rocprofv3 kernel-trace durations (bench_twopass only; radiance itself cannot be traced) |
| `qrun.sh` | the restartable job queue (`queue.txt` / `queue.done`) |
| `cmpJ.py GOLDEN A.rows B.rows` | w256c: pooled + quarter-slice paired ratios with doc-bootstrap CIs, worst docs, w/o top 3 (the full jc228 reads) |
| `rrsweep.sh NAME PREFIX "RATES" "MS"` | w256c: bench_twopass of one build, INT8 VERIFY on and off, per rate, all under one card lock |
| `aqtest.sh NAME` | w256c: test_aq with libr4d.so (the producer stages and the residual form, which ctest skips) |
| `qins.py PREFIX LINE..` | w256c: insert queue lines after the first line starting with PREFIX |
| `lsflock.sh` | w256c: list flock / bench.sh processes with their arguments (kill by PID, never by pattern) |
| `mkfinal.py` | w256c: the final e2e list (keptn's main as `mainz`, the head as `fin3`, INT8 VERIFY on as `i8on`; pass 2 reversed) |
| `*-experiment.patch` | experiments measured and not adopted (int8 slab v1, slab direct / dq drafts, dec-c2, i8v-x128, zero-pad) |
| `list-*.txt` | the KLD / speed / bench lists as run |

Rerun one comparison: `./sync.sh X REV; ssh dad1 'cd /data/w256 && ./bvar.sh X && ./gputest.sh X && ./bench.sh T 2 "main X" --rate 2 --modes a8 --m 1,8,64 --cold'`.
