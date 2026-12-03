# w241 — IQR-V4's vocabulary-weighted lm_head on our EXL3-V3 trunks (frankenmerge)

Question: does IQR-V4's vocabulary-weighted head (four trellis width classes chosen per 256-row run by token probability,
libr4d `logits_gemm_vocab`) lower our released containers' KL at equal or smaller bytes? Report:
`rad-local/workers/out/w241.md`; raw rows `data/w241/`.

## Pieces
- radiance fork branch `exp/franken-vocab-head` (on `exl3-v3` 8e0524c1): `plugin/qwen35_exl3` serves `output.k<B>.weight`
  trellis classes + `.ids` + `output.vrow` (declared as `arch/qwen35_fp8` declares them) in place of `output.weight`; gated on
  the classes being present, test `test_vocab_head` in `qwen35_exl3_test`.
- `hfslice.py URL OUT.rad PATTERN` — a sparse local copy of a remote (HF) RAD2 container with only the matching weights
  (HTTP range requests), usable as a radmix donor. Used for IQR-V4's heads (IQ2R = 4.0 b, IQ4R = 4.5 b, IQ6R = 5.0 b) and for our
  own uniform heads (3.75 release = K3.875, 5.00 release = K4.875).
- `radls.py RAD [REGEX]` — list a container's weights (shape, scheme, quantiser options, plane dtypes, bytes).
- `hashdiff.py A.rad B.rad` — per-weight content hashes of two containers: the franken check (only the head differs).
- `franken241.py GOLDEN ROWSDIR` — the KL table (paired per-document bootstrap vs the released container, the IQR-vs-ours
  equal-bytes pairs, the plugin-gate equivalence).

## Rerun (dad1: RX 9070 XT, `/data/w241`; scripts in `rad-local/workers/w241/`)
```
push-src.sh; build.sh                                   # plugin vs cmake --install of an exl3-v3 build -> /data/w241/home
dl.sh                                                   # released host-emb 2.50 / 3.00 from HF (sha256 printed)
python3 -I tools/hfslice.py https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4/resolve/main/qwen3.8-27b-iq2r-v4.rad iqr/iq2r-head.rad '^output\.'
splice.sh rel/qwen3.8-27b-exl3-v3-2.50bpw.rad iqr/iq2r-head.rad fr/fr2.50-h40.rad     # radmix drop output.weight + add the classes
echo "output.weight ours/rel3.75-head.rad" > m; tools/radmix fr/fr2.50-u3875.rad rel/...-2.50bpw.rad m   # uniform control
runq.sh                                                 # score.sh = qscore.sh's read (jc228, bf16 KV, emb in RAM) per container
python3 experiments/228-frankenmerge/franken241.py <golden-jc228 (kld.json + gen.u8)> data/w241
```
