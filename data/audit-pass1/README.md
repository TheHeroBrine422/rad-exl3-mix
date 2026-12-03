# Pass-1 audit view + hy4flash reviewer (local only)

Two scripts, no external Python packages, model `hy4flash` reasoning effort `max` only:

- `xcorp/audit_view.py` — renders our own pi sessions into an audit view with exact raw pointers,
  deduped exact turns, priority metadata only, verbatim user / final assistant / thinking / system
  text, and short tool digests; writes chunk files + a manifest.
- `xcorp/audit_review.py` — sends each chunk to the local OpenAI-compatible endpoint with
  `stream=true`, writes checkpointed JSON envelopes and a derived `cards.jsonl`, and logs measured
  timing (API usage tokens when available; otherwise clearly labelled estimates).

Both scripts are restart-safe. Run them with `python3 -P` from the worktree root
(`xcorp/tokenize.py` shadows stdlib `tokenize` when `-P` is omitted).

All data stays local. The view chunks contain retained session text and are gitignored; only
digests, cards, timing and this README are committed.

## Rebuild the full audit view

```bash
cd /workspace/forks/rad-exl3-mix-auditpass1
python3 -P xcorp/audit_view.py /workspace/pi-sessions /root/.pi/agent/sessions \
  --out data/audit-pass1/view-full4 \
  --target-tokens 100000 --min-tokens 80000 --max-tokens 120000
```

**Both roots are required, in that order**: `/workspace/pi-sessions` (archive) and
`/root/.pi/agent/sessions` (live/current, including subagent sessions not yet archived).
Roots are enumerated in the order given, sorted within each root; exact-turn dedupe keeps the
first copy. The manifest records `roots` plus `stats.by_root` (files/turns/chunks/tokens per
root), `stats.by_class`, per-chunk `roots`/`sessions`, and unique `v1-cNNNNNN` IDs — check these
before the reviewer run. Use a **fresh** `--out` dir for a full rebuild (e.g. `view-full4`):
stale chunk IDs in an older dir are skipped on restart by design. No `--session-list`, no
`--budget-tokens`: this processes **every** deduped session in the manifest. Measured on a
fresh two-root build in `view-full4` on 2026-11-15: **97.45M estimated prompt tokens / 840
chunks**, median 117.8k, max 118,071, **zero chunks >120k**; 15 tail chunks are <80k where a
class/priority buffer ends. Live session roots keep growing, so rebuild fresh before launch. The design's earlier 50–55M estimate undercounted tool digests (8 key lines each).
Re-running the command skips finished chunk files and rebuilds the manifest from them;
outputs are written `.part` then renamed. Expect several minutes on the VM. The priority map
is `lead/worker = 1`, `idea = 2`, `mining/watchdog = 3`; no session class is excluded.

Smoke-only flags (NOT for the full pass): `--session-list data/audit-pass1/smoke-sessions.json`
(15 stratified sessions, ~51.6k est view tokens) and `--budget-tokens 52000`.

## Smoke test (already run during implementation; 2 requests only)

```bash
cd /workspace/forks/rad-exl3-mix-auditpass1
python3 -P xcorp/audit_view.py /workspace/pi-sessions /root/.pi/agent/sessions \
  --out data/audit-pass1/view \
  --session-list data/audit-pass1/smoke-sessions.json --budget-tokens 52000
python3 -P xcorp/audit_review.py \
  --view-dir data/audit-pass1/view --out data/audit-pass1/results-smoke \
  --concurrency 1 --limit 2 --chunk-ids ab8b70fa8f3-0000,a501c5ee7ac-0000 --timeout 300
```

## Full pass (lead launches this after review)

```bash
cd /workspace/forks/rad-exl3-mix-auditpass1
python3 -P xcorp/audit_review.py \
  --view-dir data/audit-pass1/view-full4 --out data/audit-pass1/full \
  --concurrency 4 --timeout 900 \
  > data/audit-pass1/full-run.log 2>&1
```

There is deliberately **no `--limit`, `--chunk-ids` or time cap**: this command processes the
entire manifest, including all priority classes, and may take 16–24 h. It is pausable and
resumable. `--concurrency` is clamped to 6 (4 is the default; use 1–2 only for smoke).
To run it detached, wrap that exact command in `setsid nohup bash -c '...' < /dev/null &`.

### Pause / resume

- Exact-PID termination: the runner writes its PID to `data/audit-pass1/full/runner.pid`.
  `kill "$(cat data/audit-pass1/full/runner.pid)"` sends SIGTERM; the handler stops submitting
  new chunks, lets in-flight requests finish and checkpoint, then exits with `"paused": true`.
  Never use `pkill -f` here.
- Pause without killing: `touch data/audit-pass1/full/STOP`. The file is checked between
  chunks; the same graceful drain applies.
- Resume (same command as above, after removing STOP):

```bash
rm -f data/audit-pass1/full/STOP
cd /workspace/forks/rad-exl3-mix-auditpass1
python3 -P xcorp/audit_review.py \
  --view-dir data/audit-pass1/view-full4 --out data/audit-pass1/full \
  --concurrency 4 --timeout 900 \
  >> data/audit-pass1/full-run.log 2>&1
```

Re-running the command skips chunks with a finished, error-free final envelope and retries
pending chunks and error chunks. Files ending in `.part` are never counted as done; they are
overwritten on retry. There is no early stop for elapsed time or "enough for tonight" — only
STOP / SIGTERM / an actual error pauses the run.

### Lead launch on 2026-11-30 (fresh view)

The launched view is `view-full5`, rebuilt from both live roots immediately before launch.
Use the wrapper so the watchdog gets `AUDITFULL STARTED` / `AUDITFULL DONE` sentinels:

```bash
setsid nohup /workspace/rad-local/bin/launch-audit-full.sh \
  > /workspace/logs/audit-full-launch.log 2>&1 < /dev/null &
echo $! > /workspace/logs/audit-full.pid
```

The wrapper runs the full command with no limit. Defaults are `--concurrency 2 --timeout 1200`
after the first launch at concurrency 4 produced two 900-second timeouts on a busy local endpoint:
`AUDIT_CONCURRENCY`/`AUDIT_TIMEOUT` can override them. Pause/resume exactly as described above;
rerunning the wrapper is safe and resumes finished chunks. Error chunks are retried because only
final envelopes with no `timing.errors` count as done; a restart-skip bug that skipped any existing
result file (including errors) was fixed during the first restart.

## Outputs

- `data/audit-pass1/view-full4/manifest.json` — root list (in order), chunk list, priority
  map, dedupe stats with per-root and per-class counts.
- `data/audit-pass1/view-full4/chunks/<chunk_id>.json` — prompt plus `view_items` with exact refs.
- `data/audit-pass1/full/results/<chunk_id>.json` — envelope with `cards` and measured `timing`.
  `review_status` is `done` only when `timing.errors` is empty.
- `data/audit-pass1/full/cards.jsonl` — all cards with chunk/model/commit metadata; regenerated
  from result files on each run (safe to restart).

Timing fields: `prompt_tokens_api` / `completion_tokens_api` come from server usage when
present and are `null` otherwise; `*_est` are character-based estimates (`--cpt`, default 3.6)
that include the system message and thinking text. `token_source` says which was used.
`ttft_ms` is measured at the first streamed content or reasoning delta; `prefill_tok_s` and
`decode_tok_s` use whichever token counts `token_source` reports.
