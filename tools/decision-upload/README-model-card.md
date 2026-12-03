---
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

**Requires radiance with the decision-readout PR** (work in progress: https://codeberg.org/StillDeadcode/radiance/pulls/789), built from commit `bd138c0a`
(`pr/decision-readout`; the converter used also has the one follow-up commit that only improves a refusal message).
**Files may be replaced after the PR is rebased onto radiance 2.5.0.**

## Models

| family | model | source repo | size (GiB) | template | licence |
|---|---|---|---|---|---|
| GLiDE | [`GLiDE-0.8B`](glide/GLiDE-0.8B/GLiDE-0.8B-iq8r.rad) | [fastino/GLiDE-0.8B](https://huggingface.co/fastino/GLiDE-0.8B) | 0.95 | `glide` | Fastino Community License (see Licences) ([`LICENSE`](glide/GLiDE-0.8B/LICENSE)) |
| GLiDE | [`GLiDE-2B`](glide/GLiDE-2B/GLiDE-2B-iq8r.rad) | [fastino/GLiDE-2B](https://huggingface.co/fastino/GLiDE-2B) | 2.24 | `glide` | Fastino Community License (see Licences) ([`LICENSE`](glide/GLiDE-2B/LICENSE)) |
| GLiDE | [`GLiDE-9B`](glide/GLiDE-9B/GLiDE-9B-iq8r.rad) | [fastino/GLiDE-9B](https://huggingface.co/fastino/GLiDE-9B) | 8.38 | `glide` | Fastino Community License (see Licences) ([`LICENSE`](glide/GLiDE-9B/LICENSE)) |
| GLiDE | [`GLiDE-27B`](glide/GLiDE-27B/GLiDE-27B-iq8r.rad) | [fastino/GLiDE-27B](https://huggingface.co/fastino/GLiDE-27B) | 26.04 | `glide` | Fastino Community License (see Licences) ([`LICENSE`](glide/GLiDE-27B/LICENSE)) |
| PKU-KCL-Meteor-v1.5 | [`PKU-KCL-Meteor-v1.5-0.8B`](meteor/PKU-KCL-Meteor-v1.5-0.8B/PKU-KCL-Meteor-v1.5-0.8B-iq8r.rad) | [chiranko/PKU-KCL-Meteor-v1.5-0.8B](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-0.8B) | 1.14 | `meteor` | **CC-BY-NC-4.0 (non-commercial)** ([`LICENSE`](meteor/PKU-KCL-Meteor-v1.5-0.8B/LICENSE)) |
| PKU-KCL-Meteor-v1.5 | [`PKU-KCL-Meteor-v1.5-2B`](meteor/PKU-KCL-Meteor-v1.5-2B/PKU-KCL-Meteor-v1.5-2B-iq8r.rad) | [chiranko/PKU-KCL-Meteor-v1.5-2B](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-2B) | 2.86 | `meteor` | **CC-BY-NC-4.0 (non-commercial)** ([`LICENSE`](meteor/PKU-KCL-Meteor-v1.5-2B/LICENSE)) |
| PKU-KCL-Meteor-v1.5 | [`PKU-KCL-Meteor-v1.5-4B`](meteor/PKU-KCL-Meteor-v1.5-4B/PKU-KCL-Meteor-v1.5-4B-iq8r.rad) | [chiranko/PKU-KCL-Meteor-v1.5-4B](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-4B) | 5.16 | `meteor` | **CC-BY-NC-4.0 (non-commercial)** ([`LICENSE`](meteor/PKU-KCL-Meteor-v1.5-4B/LICENSE)) |
| PKU-KCL-Meteor-v1.5 | [`PKU-KCL-Meteor-v1.5-9B`](meteor/PKU-KCL-Meteor-v1.5-9B/PKU-KCL-Meteor-v1.5-9B-iq8r.rad) | [chiranko/PKU-KCL-Meteor-v1.5-9B](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-9B) | 9.24 | `meteor` | **CC-BY-NC-4.0 (non-commercial)** ([`LICENSE`](meteor/PKU-KCL-Meteor-v1.5-9B/LICENSE)) |
| Adjudex | [`adjudex-4b-v7`](adjudex/adjudex-4b-v7/adjudex-4b-v7-iq8r.rad) | [newsbang/adjudex-4b-v7](https://huggingface.co/newsbang/adjudex-4b-v7) | 5.16 | `adjudex` | Apache-2.0 ([`LICENSE`](adjudex/adjudex-4b-v7/LICENSE)) |
| Adjudex | [`adjudex-9b-v5`](adjudex/adjudex-9b-v5/adjudex-9b-v5-iq8r.rad) | [newsbang/adjudex-9b-v5](https://huggingface.co/newsbang/adjudex-9b-v5) | 9.23 | `adjudex` | Apache-2.0 ([`LICENSE`](adjudex/adjudex-9b-v5/LICENSE)) |
| Adjudex | [`adjudex-27b-v5`](adjudex/adjudex-27b-v5/adjudex-27b-v5-iq8r.rad) | [newsbang/adjudex-27b-v5](https://huggingface.co/newsbang/adjudex-27b-v5) | 26.04 | `adjudex` | Apache-2.0 ([`LICENSE`](adjudex/adjudex-27b-v5/LICENSE)) |
| pplx-decider | [`pplx-decider-flash-v1.3`](pplx/pplx-decider-flash-v1.3/pplx-decider-flash-v1.3-iq8r.rad) | [perplexity-ai/pplx-decider-flash-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) | 5.16 | `pplx` | Apache-2.0 ([`LICENSE`](pplx/pplx-decider-flash-v1.3/LICENSE)) |
| pplx-decider | [`pplx-decider-v1.3`](pplx/pplx-decider-v1.3/pplx-decider-v1.3-iq8r.rad) | [perplexity-ai/pplx-decider-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) | 26.04 | `pplx` | Apache-2.0 ([`LICENSE`](pplx/pplx-decider-v1.3/LICENSE)) |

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
| `GLiDE-0.8B-iq8r.rad` | 4 | 4/4 | 4/4 | 0.0156 | 0.0385 |
| `GLiDE-2B-iq8r.rad` | 4 | 4/4 | 4/4 | 0.0039 | 0.0102 |
| `GLiDE-9B-iq8r.rad` | 4 | 4/4 | 4/4 | 0.0031 | 0.0063 |
| `GLiDE-27B-iq8r.rad` | 4 | 4/4 | 4/4 | 0.0082 | 0.0137 |
| `PKU-KCL-Meteor-v1.5-0.8B-iq8r.rad` | 4 | 4/4 | 4/4 | 0.0079 | 0.0161 |
| `PKU-KCL-Meteor-v1.5-2B-iq8r.rad` | 4 | 4/4 | 4/4 | 0.0068 | 0.0103 |
| `PKU-KCL-Meteor-v1.5-4B-iq8r.rad` | 4 | 4/4 | 4/4 | 0.0050 | 0.0090 |
| `PKU-KCL-Meteor-v1.5-9B-iq8r.rad` | 4 | 4/4 | 4/4 | 0.0092 | 0.0189 |
| `adjudex-4b-v7-iq8r.rad` | 4 | 4/4 | 4/4 | 0.0130 | 0.0284 |
| `adjudex-9b-v5-iq8r.rad` | 4 | 4/4 | 3/4 | 0.0050 | 0.0083 |
| `adjudex-27b-v5-iq8r.rad` | 4 | 4/4 | 3/4 | 0.0056 | 0.0089 |
| `pplx-decider-flash-v1.3-iq8r.rad` | 4 | 4/4 | 4/4 | 0.0041 | 0.0068 |
| `pplx-decider-v1.3-iq8r.rad` | 4 | 4/4 | 4/4 | 0.0114 | 0.0245 |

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
curl -s localhost:8000/v1/systemone -d '{"state": "customer: my invoice is wrong\nagent: let me check", "questions": {
  "flag": {"type": "noul", "instructions": "Should this be escalated to a human?", "criteria": {"true": "Yes, clearly", "false": "No, or not stated"}},
  "route": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "Billing questions", "tech": "Technical issues"}}}}'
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
