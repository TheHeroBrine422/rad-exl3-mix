# 4070 container /data (the 4070 sandbox's data volume) — keep / delete plan (lead, 12-02; awaiting the user's OK)

Inventory (`inv-data.json`, `inv-yb.json`, `rad-local/bin/yb_inventory.py`): 1,079 GB total; `yb/` 1,002 GB of which 981 GB is
`.safetensors` (quantized Qwen3.5-0.8B weight levels for experiment arms + Hessian snapshots); everything outside `yb/` 77 GB.
Every large `yb/` group is a logged experiment with its code in the repo (d1103–d1113, w01–w103: LOG.md entries and
`proxy2b/exp/*` READMEs; results already in LOG / INDEX), so the weights are re-creatable from code if ever needed.

## Keep whole (≈ 99 GB of safetensors + their small files)
- `yb/hconv/` (47.7 GB) — the 27B Σdy² cumulative snapshots (#33-25 / #33-27): needed for v4.md B28's KL check at reduced N.
- `yb/w06-heal/` (21.2 GB) — the frozen-code healing harness data; w250 builds on it.
- `yb/q-k{2,3,4}{base,cub}*` (30.4 GB) — the plain / cubic 0.8B reference levels, 6 seeds at K2 / K3, 2 at K4.

## Keep the small stuff everywhere
- Every non-`.safetensors` file in `yb/` (~21 GB: result.txt, logs, json/jsonl, .f32 score rows, .npz, .bin, .pt, .so).
- Everything outside `yb/` (77 GB: `challenge/` 47 GB = the public challenge download, `cal2b/` 11 GB, `models/` 6 GB, goldens
  g08-* / g2b-*, Hessians h08 / h2b, src, torch_ext, xcorp, pisess, logs).

## Delete
- `.safetensors` under `yb/` outside the keep list: ≈ 882 GB (d1109 182 GB, d1108 91, d1111 87, d1103 80, d1105 77, w64 70, snap* 32
  (YAQA Sketch B), q-k* experiment arms (eB, dy, bdiag, yb, edycub, dymix, dylong, edy, exh, exw, pis, pmix, bhout, …) ~120, w103 25,
  d1107 24, d1112 16, d1106 14, w79 10, sib27test 9, w07 7, d1104 7, w10 6, w75 3, d1113 3, small rest).
- a stray credentials file in `/data` — remove or move somewhere safer (user's call; details in `rad-local`).

## Then
Copy the kept ≈ 196 GB into the workspace (`/workspace/data-ext/radiance-data-4070/`, 450 GB free) or box2 `/hero` (3.2 TB) — the
user's call; the reorg places it later.

## Delete command (inside the container, after the OK; prints what it removes first)
```
cd /data/yb && find . -name '*.safetensors' \
  -not -path './hconv/*' -not -path './w06-heal/*' \
  -not -path './q-k[234]base*' -not -path './q-k[234]cub*' -print | wc -l     # dry run: count
# then the same with -delete instead of -print | wc -l
```
