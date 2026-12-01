# harrier-oss-v1 in radiance: reference and check (w248)

Checks that radiance's `/v1/embeddings` matches sentence-transformers for Microsoft's
harrier-oss-v1 270M / 0.6B / 27B. Radiance side: fork branch `exp/harrier` (plugin
`arch/gemma3text_emb` for the Gemma3TextModel 270M / 27B; the 0.6B Qwen3Model is upstream's
`arch/qwen3_embed`). Results: `data/harrier/` and `rad-local/workers/out/w248.md`.

| file | what |
|---|---|
| `gen_texts.py` | writes `texts.json` (44 texts: short / medium / long up to 6.8k tokens, code, 10 languages, the three prompts, 8 query-doc retrieval pairs; long texts are radiance's public LICENSE and `arch/qwen3_embed/qwen3_embed.cpp` at v2.4.1) |
| `texts.json` | the fixed set |
| `ref.py` | sentence-transformers reference, fp32 CPU, one text a call; `vecs.npy`, `ids.json`, `meta.json`; `--only` for a subset (27B) |
| `check.py` | the gates against a running server: token ids via `/tokenize`, cosine (batched mixed lengths and single), retrieval top-1, `dimensions`; `--only` for a subset |
| `winsens.py` | 27B: the reference on long-license with the sliding window widened, to show the window matters (cosine 0.36) |

## Rerun

Reference (CPU box, venv with `transformers==4.57.6`, `sentence-transformers` 5.7, `datasets`, `pillow`, torch CPU):

```sh
python gen_texts.py <radiance checkout> > texts.json          # already committed
python ref.py hf/270m texts.json ref/270m --threads 12
python ref.py hf/0.6b texts.json ref/0.6b --threads 12
# 27B: sentence-transformers 5.7 tries to load an image processor because tokenizer_config.json
# names processor_class Gemma3Processor; point it at a symlinked copy of the checkpoint whose
# tokenizer_config.json drops that key (the tokenizer is unchanged).
python ref.py hf/27b-st texts.json ref/27b --threads 30 --only <the 29 short ids in data/harrier/README.md>
python ref.py hf/27b-st texts.json ref/27b --threads 30 --only long-license
```

Radiance (one card each for 270M / 0.6B; the 27B is 54 GiB bf16, two cards):

```sh
rad-convert hf/270m -o harrier-oss-v1-270m-bf16.rad --max-ctx 32768
radiance --model harrier-oss-v1-270m-bf16.rad --tp 1 --port 8011 \
    --max-model-len 32768 --max-num-seqs 64 --max-num-batched-tokens 32768
python check.py http://127.0.0.1:8011 ref/270m texts.json --out check-270m.json
```
