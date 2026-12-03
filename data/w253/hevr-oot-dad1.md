### oot, V3 2.00, DFlash2 on

| metric | host-emb | vram | host-emb / vram |
|---|---|---|---|
| prefill 2k tok/s | 2954.9 | 2957.0 | 0.999 |
| prefill 8k tok/s | 2987.0 | 2980.8 | 1.002 |
| prefill 16k tok/s | 2875.6 | 2873.2 | 1.001 |
| decode 0 ms/step | 30.4 | 30.4 | 0.999 |
| decode 8k ms/step | 31.6 | 31.6 | 0.999 |
| batch 4 agg tok/s | 164.5 | 161.5 | 1.018 |
| batch 8 agg tok/s | 273.9 | 270.7 | 1.012 |
| server budget: static weights / kv cache / already held (DFlash2 on, 2-slot row) | 8.42 GiB / 2.71 GiB / 2.90 GiB | 8.66 GiB / 2.71 GiB / 2.71 GiB | |

### oot, V3 2.00, DFlash2 off

| metric | host-emb | vram | host-emb / vram |
|---|---|---|---|
| prefill 2k tok/s | 3000.7 | 3000.0 | 1.000 |
| prefill 8k tok/s | 3008.4 | 3009.3 | 1.000 |
| prefill 16k tok/s | 2903.8 | 2893.5 | 1.004 |
| decode 0 ms/step | 23.6 | 23.6 | 1.000 |
| decode 0 tok/s | 42.4 | 42.4 | 1.000 |
| decode 8k ms/step | 24.7 | 24.7 | 1.000 |
| decode 8k tok/s | 40.4 | 40.4 | 1.000 |
| batch 4 agg tok/s | 152.9 | 152.8 | 1.001 |
| batch 8 agg tok/s | 256.3 | 256.6 | 0.999 |
| server budget: static weights / kv cache / already held (DFlash2 off, 2-slot row) | 6.86 GiB / 2.29 GiB / 2.71 GiB | 7.11 GiB / 2.29 GiB / 2.50 GiB | |

### oot, V3 3.00, DFlash2 on

| metric | host-emb | vram | host-emb / vram |
|---|---|---|---|
| prefill 2k tok/s | 2954.9 | 2957.7 | 0.999 |
| server budget: static weights / kv cache / already held (DFlash2 on, 2-slot row) | 11.42 GiB / 828.31 MiB / 2.47 GiB |  | |

### oot, V3 3.00, DFlash2 off

| metric | host-emb | vram | host-emb / vram |
|---|---|---|---|
| prefill 2k tok/s | 2997.1 | 3000.0 | 0.999 |
| prefill 8k tok/s | 3008.8 | 2997.1 | 1.004 |
| prefill 16k tok/s | 2893.7 | 2883.5 | 1.004 |
| decode 0 ms/step | 27.8 | 27.8 | 1.000 |
| decode 0 tok/s | 36.0 | 36.0 | 1.000 |
| decode 8k ms/step | 28.9 | 28.9 | 1.001 |
| decode 8k tok/s | 34.6 | 34.6 | 0.999 |
| batch 4 agg tok/s | 146.0 | 146.1 | 0.999 |
| batch 8 agg tok/s | 246.8 | 246.3 | 1.002 |
| server budget: static weights / kv cache / already held (DFlash2 off, 2-slot row) | 9.87 GiB / 2.29 GiB / 2.47 GiB | 10.24 GiB / 2.18 GiB / 2.37 GiB | |

