# tools/ — maintained, reusable code

Everything here is code we run again (the production quantizer, the mixer / solver / search, the evaluation helpers, the QAD queue). One-off work of a single
experiment lives in [`../experiments/`](../experiments/), what was published in [`../releases/`](../releases/), corpus builders in [`../corpora/`](../corpora/).
Old paths (`v3/e3`, `pipeline/`, `mix/`, ...): [`../docs/experiments/PATHS.md`](../docs/experiments/PATHS.md).

| dir | what | was |
|---|---|---|
| [`quantize/`](quantize/README.md) | our EXL3 quantizer wrapper `ourq.py`, embedding / head quantizers, level fits, `exl3-patches/` (patch series against exllamav3 `a3bfbfd0`) | `quantize/` |
| [`pipeline/`](pipeline/README.md) | the V3 production quantizer (package `rxq`, `rxrun`, hosts, tests, `config/v3.toml`); deployed to box2 / iceman as `queue/code/tools/pipeline` | `pipeline/` |
| [`e3/`](e3/README.md) | CPU trellis-proxy toolkit and the quantizer kernels `rxq` builds at run time (`exl3frac`, `exl3frac2`, `exl3cb`, `exl3hash`, `tilecd`) | `v3/e3` |
| [`mix/`](mix/README.md) | `radmix` (reflink container mixer), `hproxy`, `headdec`, `paired.py` (paired bootstrap), `evalq.sh` | `mix/` |
| [`store/`](store/README.md) | tensor store: scan / census / assemble / tdverify | `store/` |
| [`knapsack/`](knapsack/README.md) | knap3 / knap4 (`nf/`) and knap5 (`reprice/`), the solvers `[knap]` in `config/v3.toml` points at | `v3/nf`, `v3/levels/reprice` |
| [`levels/`](levels/README.md) | ladder drivers (`levels.sh`, `ladder2.sh`, chains, queues) | `v3/levels` |
| [`search/`](search/README.md) | sensitivity model + DP (`kfit2.py`), streaming search `auto/`, the V3 search driver `v3/`, `refit/` (kfit3), leaderboard tools `lb/`, fixture mixes | `search/` |
| [`eval/`](eval/README.md) | KL evaluation helpers, golden builders `gold27/`, per-document readout `docstat/`, RULER harness `ruler/`, radiance KLD-path patches | `eval/` |
| [`proxy2b/`](proxy2b/README.md) | the 0.8B / 2B proxy harness (`common.py`, `evalq.py`, `mkgold.py`, `pcmp.py`, ...) | `proxy2b/` |
| [`qad/`](qad/README.md) | the QAD code lineage (trainers, queue `qadq/`), deployed as `queue/code/tools/qad/<name>` | `v3/qad*` |
| `decision-upload/` | upload of the decision-readout models (w255) | unchanged |
