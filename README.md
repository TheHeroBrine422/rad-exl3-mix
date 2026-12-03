# rad-exl3-mix

Mixed-K EXL3 quantization for [radiance](https://codeberg.org/StillDeadcode/radiance): our own EXL3 quants at
K1–8 per tensor, a fitted sensitivity model plus an exact knapsack solver choosing the per-tensor mix, and the
KLD evaluation and search pipeline around it. Built for the radiance quantization challenge (Qwen3.8-27B).

**Released:** [EXL3-V2 containers](https://huggingface.co/Hero422/qwen3.8-27b-exl3-v2-rad), 16 sizes from 1.5 to
9.0 bpw. Method: [`docs/design/archive/v2.md`](docs/design/archive/v2.md). Next: EXL3-V3 (integer compute, finer K;
[`docs/design/v3.md`](docs/design/v3.md), [`docs/ROADMAP.md`](docs/ROADMAP.md)).

## EXL3-V2 results

Scores from the challenge leaderboard (private corpus, published 2026-11-01). Real bpw = file bytes × 8 /
26,895,998,464. turboderp's EXL3 ladder (EXL3-V1) is interpolated to the same size along its own leaderboard entries.
EXL3-V2 is 10–31% below it, level with IQR-V3 from 2.5 to 4.5 bpw and 11–37% below IQR-V3 from 5.5 bpw up (model
card: comparison table).

| size | real bpw | KLD | top-1 | EXL3-V1 at the same size |
|---|---|---|---|---|
| 1.50 | 1.494 | **0.51233** | 73.4% | — |
| 1.75 | 1.738 | **0.29688** | 79.4% | 0.41 (**-28%**) |
| 2.00 | 1.988 | **0.16439** | 84.9% | 0.226 (**-27%**) |
| 2.50 | 2.494 | **0.06660** | 90.2% | 0.0902 (**-26%**) |
| 3.00 | 2.999 | **0.03063** | 93.6% | 0.0444 (**-31%**) |
| 3.50 | 3.498 | **0.01712** | 95.4% | 0.0247 (**-31%**) |
| 4.00 | 3.998 | **0.00828** | 96.7% | 0.0109 (**-24%**) |
| 4.50 | 4.500 | **0.00480** | 97.6% | 0.00549 (**-13%**) |
| 5.00 | 5.000 | **0.00256** | 98.2% | 0.00286 (**-10%**) |
| 5.50 | 5.492 | **0.00153** | 98.6% | 0.00173 (**-11%**) |
| 6.00 | 5.981 | **0.000914** | 99.0% | 0.00108 (**-15%**) |
| 6.50 | 6.495 | **0.000602** | 99.2% | — |
| 7.00 | 7.001 | **0.000450** | 99.3% | — |
| 7.50 | 7.316 | **0.000393** | 99.3% | — |
| 8.00 | 8.001 | **0.000341** | 99.4% | — |
| 9.00 | 9.001 | **0.000283** | 99.4% | — |

Data behind it: `data/v2/` (every measurement, proxy tables, the final fit, the picks), mixes: `releases/v2/mixes/`.

| dir | contents |
|---|---|
| `tools/` | maintained, reusable code (each dir has a README): `quantize/` (our EXL3 quantizer `ourq.py`, embedding quant, level fits, `exl3-patches/`), `pipeline/` (the V3 production quantizer, package `rxq`; `config/v3.toml` pins the freeze settings with their evidence), `e3/` (CPU trellis proxy toolkit + the quantizer kernels `rxq` builds at run time), `mix/` (`hproxy`, `radmix` reflink container mixer, paired bootstrap), `store/` (tensor store), `knapsack/` (knap3 / knap4 / knap5 solvers), `levels/` (ladder drivers), `search/` (`kfit2.py` sensitivity model, streaming search `auto/`, the V3 search driver `v3/`, leaderboard tools `lb/`), `eval/` (KLD scoring helpers, golden builders, RULER long-context harness `ruler/`, radiance KLD-path patches), `proxy2b/` (0.8B / 2B proxy harness), `qad/` (the QAD code lineage: trainers, queue `qadq/`), `decision-upload/` |
| `experiments/` | one folder per [INDEX](docs/experiments/INDEX.md) number that has code: `experiments/<NNN-slug>/` (old worker dirs are sub-folders); the INDEX `folder` column links them |
| `releases/` | what was published: `v1/`, `v2/`, `v3/` (build / verify / publish scripts, model cards), `v3.1/`, `datasets/` |
| `corpora/` | corpus builders and provenance: `xcorp/`, `xgap/`, `audit/`, calib pools + the provenance ledger (`pools/`), DS4.1-F pools (`ds41/`), slice pickers (`slices/`, `pickers/`) |
| `data/` | result tables, one folder per topic (`data/<topic>`; `data/README.md` maps topics to INDEX numbers) |
| `docs/` | experiment tracker and logs (`experiments/`: INDEX, BACKLOG, monthly `log/`), design notes (`design/`, `design/archive/`), research surveys, side work (`side/`), archive |
| `paper/` | the (out-of-date, LLM-written) EXL3-V2 / V3 paper draft |

## How a released container is assembled

The released containers are on Hugging Face; this documents how they were built. Every V2 container is a weight-by-weight mix (`tools/mix/radmix.cpp`, reflinks: no copy) of a base container and donors:
- **base:** EXL3-V1's 4.00 container, `q38-27b-sc4.00-e4.rad` (= `qwen3.8-27b-exl3-4.00bpw.rad` in the
  [EXL3-V1 repo](https://huggingface.co/Hero422/qwen3.8-27b-exl3-turboderp-ladder)); tensors a mix does not name
  (3 of the 16 mixes keep its embedding) come from it;
- **`${RXM_MODELS}/q38-27b-*.rad`:** other EXL3-V1 containers (sc/plain = the repo's SC / `-plain` files; e3–e6 =
  3–6-bit embedding) and `q38-27b-bf16.rad` (`rad-convert` of the bf16 checkpoint, no recipe);
- **`${RXM_OURS}/ours-K<k>.rad`, `hd-K<k>.rad`:** our quants, made by step 1 below (not published: ~200 GB).

```
tools/mix/build.sh                       # builds tools/mix/radmix (and hproxy, headdec); needs RXM_RADIANCE and RXM_PLUGIN
export RXM_OURS=... RXM_MODELS=...
envsubst < releases/v2/mixes/qwen3.8-27b-exl3-v2-4.00bpw.mix > /tmp/4.00.mix
tools/mix/radmix out-4.00.rad $RXM_MODELS/q38-27b-sc4.00-e4.rad /tmp/4.00.mix
```

Byte-identical output needs the exact base container we used (our local `q38-27b-sc4.00-e4.rad`, 13,693,493,248
bytes; the EXL3-V1 4.00 file on the leaderboard is 13,679,634,145 bytes; we have not checked which tensors differ)
and our original `ours-K*` containers; re-quantizing them is not guaranteed to be bit-reproducible.

## Run the pipeline

Needs: AMD RDNA4 card(s) with ROCm; radiance 1.13.0 + the `qc-exl3-ladder` plugins
([PR #292](https://codeberg.org/StillDeadcode/radiance/pulls/292)) and a server build with the KLD recorder
(`tools/eval/radiance-patches/`); exllamav3 1.6.3 in a torch-ROCm venv with `tools/quantize/exllamav3-quantize-head-memory.patch`
(`tools/quantize/exllamav3-environment.txt`); the challenge dataset `StillDeadcode/qwen3.8-27b-quant-challenge` (calib
Hessians, corpus, bf16 golden); the bf16 checkpoint `Qwen/Qwen3.8-27B`.

1. **Quantize** every linear at K1–8: `tools/quantize/ourq.py -K k -o OUT` (resumable per layer), container with
   `tools/quantize/ourconv.sh` (both driven by `tools/quantize/ourchain2.sh`). Heads: `--only-head`. ~40–80 min per K per card.
2. **Proxy table:** `tools/mix/build.sh`, then `tools/mix/hproxy CKPT HESS out.jsonl tag=container.rad ...`.
3. **Slices:** pools in `corpora/pools/pools.json`; `corpora/pickers/calib_slice.py` picks documents of a pool,
   `corpora/pickers/golden_pick.py` cuts the matching golden and corpus.
4. **Evaluate a mix:** `tools/mix/radmix` + `tools/eval/gold2.sh` (KLD + top-1 + per-row scores), or the queue workers
   `tools/search/auto/evalq2.sh`.
5. **Fit + solve:** `tools/search/kfit2.py KNAPDIR TARGETS` (env `KFIT_*`, see its header) writes the mixes and a report.
6. **Stream:** `tools/search/auto/auto.sh` with `state/stream` (fit → queue → evaluate, unattended); final:
   `tools/search/auto/finalsel.py` (candidates on the held-out slice) + `tools/search/auto/vpick.py` (paired-bootstrap picks).

The scripts were written for one GPU box and still assume its layout (next section); expect to adapt paths.

## Paths

Machine paths are environment variables. The defaults are the layout of the GPU box everything ran on, so nothing
needs setting there.

| variable | default | what |
|---|---|---|
| `RXM_WORK` | `/root` | work dir on the GPU box: `auto/`, `knap/`, `evq/`, `golden-*/`, `corpus/`, `challenge/`, card locks |
| `RXM_MODELS` | `$RXM_WORK/models/final` | EXL3-V1 containers (`q38-27b-<tag>.rad`) and their recipes (`<tag>.recipe`, as in `releases/v1/results/*.recipe`) |
| `RXM_OURS` | `/data/ours` | our K1–8 containers (`ours-K<k>.rad`, `hd-K<k>.rad`) |
| `RXM_MIX` | `/data/mix` | scratch for mixed containers (`radmix` output) |
| `RXM_RADIANCE` | `$RXM_WORK/install-card` | radiance install (`bin/rad-convert`, `share/radiance`) |
| `RXM_PLUGIN` | `$RXM_WORK/radiance-hero/plugin/exl3import` | the exl3import plugin of the qc-exl3-ladder plugins (EXL3 host decoder for `tools/mix/build.sh`) |
| `RXM_KLDBIN0` | `$RXM_WORK/radiance-kldgold` | the KLD-recorder build used by `tools/eval/gold2.sh` when `BIN` is not set |
| `RXM_KLDBIN` | `$RXM_WORK/radiance-kldgold-fast` | radiance server built with the KLD recorder (`tools/eval/radiance-patches/`) |
| `RXM_CKPT` | `/data/workspace/models/qwen38-27b-bf16` | bf16 checkpoint |
| `RXM_CONVDIR` | `/workspace` | rad-convert's working dir (reads `models/qwen38-27b-bf16` from it) |
| `RXM_VENV` | `/data/venv-exl3` | Python venv with torch (ROCm) + exllamav3 |
| `RXM_TEMPLATE` | turboderp's SC 4.00 `config.json` | template config for our exports |
| `RXM_LOGS` | `/workspace/logs` | logs of the CPU sweeps (`tools/e3`) |

Scripts also expect the GPU box's flat layout under `$RXM_WORK`: `hproxy/` (= `tools/mix/`), `ourq/` (= `quantize/`),
`knap/` (`tools/search/kfit2.py` + its data), `auto/` (= `tools/search/auto/`), `gold2.sh`, `golden_pick.py`, `aggscore.py`.
`releases/v1/` keeps its original absolute paths: it is the record of what ran.

Names: EXL3-V1 = the turboderp port; EXL3-V2 = mixed-K EXL3 on the f16-activation kernel; EXL3-V3 = integer compute.

## Credits

Code we derive from is listed in [NOTICE](NOTICE). Ideas and work this project builds on:

- **turboderp** — EXL3 and exllamav3 (format, trellis codes, quantiser); the EXL3-V1 ladder.
- **Tseng et al., QTIP** — the computed-codebook trellis EXL3 is based on; **YAQA** — output-side Hessians (our
  diagonal H_out variant).
- **Deadcode** — radiance, the quantization challenge, and the IQR whitepapers (two-pass prefill, act order and bf16
  row-scale ideas we tested).
- **Dylan Johnston (Dyluhn)** — radiance-exl3, which our first EXL3 kernels were based on (see NOTICE).
- **Code 000** — early EXL3 kernels, a lot of the research we read, and window residency (radiance #412), which our
  D-LSA runtime option builds on.
- **phillipxkang** — the security review and fixes of rad-quant-at-home.

License: Apache-2.0.
