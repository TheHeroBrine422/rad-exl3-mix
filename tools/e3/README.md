# tools/e3

CPU trellis-proxy toolkit (`e3.py`, `trellis*.py`, `viterbi*.c`, `runq.sh`, sweeps) and the quantizer kernels that `rxq` builds at run time: `exl3frac/`, `exl3frac2/`, `exl3cb/`, `exl3hash/`, `exl3int5/`, `tilecd/` (tile coordinate descent). `settle/` is the w43 CPU settle harness (`settle.py`, `plan.py`, `report.py`); the per-worker settle experiments are in `experiments/`, their raw per-job data in `data/e3-settle/`, sweep data in `data/e3-sweeps/`. Kernel sources are byte-identical to their pre-reorg versions (runtime builds hash them).
