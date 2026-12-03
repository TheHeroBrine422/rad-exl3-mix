# decision-upload

Builds and uploads the IQ8R containers of the 13 decision-readout models to `Hero422/radiance-decision-models` (w255, 2026-12-03).

- `models.tsv`: family folder, container name, source repo, template, reference json, test sets, licence files.
- `run-colo.sh` (colo, CPU): convert each model with the decision-readout converter (IQ8R recipe), then serve it on the CPU path and
  compare the shortest 3+-question request (`pick.py`) with w249's reference (`runcheck.py` in rad-local/workers/w249).
- `stage-colo.sh`: `stage/<family>/<Model>/` = container (hard link) + licence files, `MANIFEST.sha256`.
- `gen-readme.py`: the model card (`README-model-card.md` is what was uploaded).
- `upload-colo.sh`: `hf upload` per model folder; token from a mode-600 file copied only for the upload and then deleted.
- `verify-hf.py`: sha256 of every container against HF's LFS oid (paged tree API); `verify-output-2026-12-03.txt` is the result.
- `cpu-check-results.jsonl`: the pre-upload CPU check summaries. `MANIFEST.sha256`: sha256 of every uploaded file.
