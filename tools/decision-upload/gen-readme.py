#!/usr/bin/env python3
"""gen-readme.py SIZES.json OUT.md: the model card. SIZES.json = {"family/Model/file.rad": bytes}."""
import json
import sys

sizes = json.load(open(sys.argv[1]))
chk = {}
for line in open(sys.argv[3]):
    d = json.loads(line)
    chk[d["file"].removesuffix(".json")] = d
PR = "https://codeberg.org/StillDeadcode/radiance/pulls/789"
fam = {
    "glide": ("GLiDE", "glide", "Fastino Community License (see Licences)"),
    "meteor": ("PKU-KCL-Meteor-v1.5", "meteor", "**CC-BY-NC-4.0 (non-commercial)**"),
    "adjudex": ("Adjudex", "adjudex", "Apache-2.0"),
    "pplx": ("pplx-decider", "pplx", "Apache-2.0"),
}
src = {}
for line in open("models.tsv"):
    if line.startswith("#") or not line.strip():
        continue
    folder, file, repo, *_ = line.rstrip("\n").split("\t")
    src[file] = repo
order = {"glide": 0, "meteor": 1, "adjudex": 2, "pplx": 3}
rows = []
for path, n in sorted(sizes.items(), key=lambda kv: (order[kv[0].split("/")[0]], kv[1])):
    f, model, file = path.split("/")
    name, tpl, lic = fam[f]
    repo = src[file]
    rows.append(f"| {name} | [`{model}`]({path.rsplit('/', 1)[0]}/{file}) | [{repo}](https://huggingface.co/{repo}) | {n / 2**30:.2f} | `{tpl}` | {lic} ([`LICENSE`]({path.rsplit('/', 1)[0]}/LICENSE)) |")
table = "\n".join(rows)
fam_of = {file: folder.split("/")[0] for folder, file in (l.split("\t")[:2] for l in open("models.tsv") if not l.startswith("#") and l.strip())}
checks = "\n".join(
    f"| `{f}` | {c['questions']} | {c['ids_identical']}/{c['questions']} | {c['argmax_agree']}/{c['questions']} | {c['mean_maxdp']:.4f} | {c['max_maxdp']:.4f} |"
    for f, c in sorted(chk.items(), key=lambda kv: (order[fam_of[kv[0]]], sizes[fam_of[kv[0]] + '/' + kv[0].removesuffix('-iq8r.rad') + '/' + kv[0]])))
open(sys.argv[2], "w").write(rf"""---
license: other
license_name: per-model
license_link: https://huggingface.co/Hero422/radiance-decision-models#licences
tags:
- radiance
- decision-models
- qwen3.5
- int8
---

# radiance decision models, IQ8R containers

The 255-code **readout decision models** (GLiDE, PKU-KCL-Meteor-v1.5, Adjudex, pplx-decider) converted to
[radiance](https://codeberg.org/StillDeadcode/radiance) `.rad` containers in **IQ8R** (rotated int8 trunk, bf16 readout, embeddings and
norms). One folder per model, `family/Model/`, with the container and that model's licence files copied from its source repo.
Served on radiance's `/v1/systemone` and `/v1/decisions` endpoints.

**Requires radiance with the decision-readout PR** (work in progress: {PR}), built from commit `bd138c0a`
(`pr/decision-readout`; the converter used also has the one follow-up commit that only improves a refusal message).
**Files may be replaced after the PR is rebased onto radiance 2.5.0.**

## Models

| family | model | source repo | size (GiB) | template | licence |
|---|---|---|---|---|---|
{table}

13 models; every container was loaded and answered a short request on radiance's CPU path before upload (see "Pre-upload check").

## Quantization note

IQ8R is round-to-nearest int8 in the 128-wide Hadamard domain (no calibration data). On the checks used to develop the PR (per-question
probabilities versus each release's own inference code in torch, 40-55 questions per model), the mean over questions of the max |Δp| over a
question's options is about **0.003-0.010** for IQ8R (the bf16 containers: 0.002-0.005); the worst question is 2-3 percentage points
at 2B and up and 5-6 pp on the two 0.8B models; the top answer equals bf16's on nearly every question. Where this matters, convert the
originals to bf16 yourself:

```sh
rad-convert <release dir> -o model.rad --arch readout --set decision.type=readout \
    [--set decision.readout.template=meteor|adjudex|pplx]      # GLiDE names its template in decision_config.json
```

(the IQ8R containers here were made with the same command plus
`--recipe data/recipes/qwen35-readout-iq8r.recipe --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128`).

## Pre-upload check

Each container was loaded on radiance's host (CPU) path and sent the shortest request of w249's test sets that has three or more questions
(4 questions, 317-character state; one request each). Compared with the release's own inference code (torch, f32 or bf16 as the release runs):
prompt token ids identical, per-question max |Δp| over the options. A smoke test of the files, not a quality measurement (the quality
numbers are the paragraph above).

| container | questions | prompt ids identical | argmax = reference | mean max \|Δp\| | max max \|Δp\| |
|---|---|---|---|---|---|
{checks}

The two argmax misses (Adjudex 9B and 27B) are the same question, a near tie of two options in the reference (0.203 / 0.204 and 0.230 / 0.232).

## Serve

```yaml
# radiance.yaml
server:
  port: 8000
models:
  decider:
    model: glide/GLiDE-2B/GLiDE-2B-iq8r.rad
    tp: 1
    max-model-len: 16384
    max-num-batched-tokens: 16384
```

```sh
radiance --config radiance.yaml
curl -s localhost:8000/v1/systemone -d '{{"state": "customer: my invoice is wrong\nagent: let me check", "questions": {{
  "flag": {{"type": "noul", "instructions": "Should this be escalated to a human?", "criteria": {{"true": "Yes, clearly", "false": "No, or not stated"}}}},
  "route": {{"type": "choice", "instructions": "Which team?", "criteria": {{"billing": "Billing questions", "tech": "Technical issues"}}}}}}}}'
```

`max-num-batched-tokens` bounds the longest prompt, which runs whole in one step. Pictures go in `images` (Adjudex, pplx) or as image parts of
the state (GLiDE); Meteor is text only. See the PR for the request shapes and each template's limits.

## Licences

Each folder carries its source repo's licence files; they apply to that folder's container (a derivative of the source weights).

- **Adjudex** (newsbang) and **pplx-decider** (perplexity-ai): Apache-2.0 (bases: Qwen3.5 / Qwen3.8, Apache-2.0).
- **GLiDE** (fastino): **Fastino Community License**. Derivative works keep its terms: use in Production for Commercial Use by an entity
  with annual revenue above US$10 million needs a separate agreement with Fastino; any Commercial Use must display "Built with Fastino GLiDE";
  a copy of the licence and the Qwen licence/NOTICE files travel with the weights (they are in each GLiDE folder, `licenses/`).
- **PKU-KCL-Meteor-v1.5** (chiranko): weights under **CC-BY-NC-4.0, non-commercial use only**; its code under Apache-2.0; base Qwen3.5 Apache-2.0.
- These containers add no new terms; the repo's licence tag `other` means "see the folder".

## Credits

GLiDE: Fastino Inc. (fastino/GLiDE-*). PKU-KCL-Meteor-v1.5: Knowledge Computing Lab, Peking University (chiranko/PKU-KCL-Meteor-v1.5-*).
Adjudex: newsbang (newsbang/adjudex-*). pplx-decider: Perplexity (perplexity-ai/pplx-decider-*). Base models: Qwen3.5 / Qwen3.8, Alibaba Cloud.
Conversion and the radiance serving path: Hero422.
""")
