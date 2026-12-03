# w253 — keptn's oot EXL3 plugins (radiance-exl3-oot 09d77fc on stock 2.4.1) vs our V3 build (box2 w206 install = core 2.1.0 + qc-exl3-v3 9a20d9be)

Report: `rad-local/workers/out/w253.md` (private; headline first). Raw results: `data/w253/` (`equiv.txt` / `equiv.jsonl` equivalence verdicts, `rows.sha256`,
`res-dad1/` speed rows (jsonl + smi power / clock samples + server budget lines), `speed-dad1.md` full tables, `speed-dad1-compact.md` headline tables,
`hevr-oot-dad1.md` host-emb vs vram, `regress/` regression probes, `prof/` --profile-ops logs + per-op comparison, `golden-jc228s4/` the golden's kld.json + gen.u8).

Machine: dad1 (RX 9070 XT, `/root/card0.lock`, work dir `/data/w253`); box2 scripts exist but cards were never free (see the report).

| file | what |
|---|---|
| `build-stock.sh`, `build-oot.sh` | stock radiance v2.4.1 (fe12b49a, gfx1201, ROCm 10.1) -> SDK prefix; oot plugins via the repo's `install.sh` against it |
| `build-ours.sh`, `build-ours-plugins.sh` | ours (9a20d9be) rebuilt on dad1 with dad1's clang (compiler vs source check; the compared "ours" is box2's own binary, copied) |
| `dl.sh` | public HF files (V3 + V3.1, host-emb + vram) at 2.00 / 3.00 |
| `mksub.py` | golden cut (every 4th document of jc228: 161 docs, 189,195 scored rows) |
| `score.sh BUILD NAME RAD EMB [GOLDEN]`, `runlist.sh LIST` | one `--kld-ref` read (tp 1, bf16 KV, A8 as stored; EMB ram for host-emb files, vram for vram files) |
| `cmp.py`, `cmpall.py` | equivalence: abs / relative KLD difference on scored rows, paired per-doc ratio + bootstrap CI, per-row max, top-1 flags |
| `bsrv.sh BUILD TAG RAD EMB DF ML ARGS`, `bench53.py`, `mkprompts53.py` | one speed row: radiance server (YAML) + OpenAI-API client: prefill 2k / 8k / 16k, decode batch 1 (ctx 0 / 8k), batches 4 / 8, DFlash2 on / off, rocm-smi sampler |
| `mkspeed.py`, `runspeed.sh`, `list-*.txt`, `sumspeed.py`, `compact.py`, `hevr.py` | row lists, drivers, summaries (medians of the timed runs; pass 2 = reversed order) |
| `regress53.py`, `cmpdec.py`, `runreg.sh` | regressions: greedy decode logprob comparison (4 prompts x 192 tokens), image prompt, needle at 8k / 14k, DFlash2 acceptance |
| `profcmp.py` | `--profile-ops` tables of two servers, matched per (op, shape) |
| `nochain.sh`, `build-wpe.sh`, `build-wvo.sh`, `build-var.sh`, `build-pf5.sh`, `build-fix.sh`, `build-fix2.sh` | bisect variants of oot (each = oot-home with one rebuilt exl3i.so / qwen35_exl3.so) |
| `exl3i-waves-per-eu.patch` | the two-attribute fix against radiance-exl3-oot 09d77fc (`git apply --check` clean) |
| `bsrv-box2.sh`, `score-box2.sh`, `runbox2.sh`, `list-box2.txt`, `push-box2.sh` | the box2 variants (cards, TP2, locks); oot copied to box2 `/data/w253` (sdk + oot-home), runner not running |
