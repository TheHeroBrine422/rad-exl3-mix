#!/usr/bin/env python3
"""profsum176.py RES TAG INFO.txt [UNPROF_MS] [--ops OUT.jsonl] -- #176 (w138) decode-only per-op breakdown from two --profile-ops servers.

RES/serve-prof-TAG-g1.log (4k prompt, max_tokens 1: prefill only) and RES/serve-prof-TAG-g512.log (the same prompt
length + 512 decode tokens): each op row's total ms in g512 minus g1 (matched by op / geometry text) is the decode
part; divided by the decode steps the g512 request ran (RES/prof-TAG-g512.jsonl srv_decode_steps), ms per step.
Categories: trunk GEMV (an op naming a blk.N.*.weight 2-D linear), head (logits / output.weight), GDN (gdn / ssm /
conv / delta / recurrent), attention (attn / kv / flash / rope / softmax / paged / sdpa), norms, other.
INFO.txt (rad-info -v of the container) gives each weight's bytes: trunk GB/s = bytes the decode step reads for the
trunk linears / trunk GEMV time; head the same. The profiled step (server metrics, profiling syncs every op) minus the
op total = gaps; UNPROF_MS (the unprofiled 4k step from the bench) is shown beside it. Prints a table and one JSON line.
--ops OUT.jsonl: one line per decode op row (op text, category, weight name, calls / step, ms / step, weight bytes read
/ step), the input of w139's decode = fixed + sum of per-tensor terms fit."""
import json, re, sys
from collections import defaultdict

argv = sys.argv[1:]
ops_out = None
if "--ops" in argv:
    i = argv.index("--ops"); ops_out = argv[i + 1]; del argv[i:i + 2]
res, tag, info = argv[0], argv[1], argv[2]
unprof = float(argv[3]) if len(argv) > 3 else None


def table(path):
    lines = open(path, errors="replace").read().splitlines()
    st = [i for i, l in enumerate(lines) if l.startswith("per-op timing")]
    rows = {}
    if not st:
        return rows
    for l in lines[st[-1]:]:
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\w+)\s+(\S+)\s+([\d.]+|-)\s+(.*)", l)
        if m:
            key = m.group(7).strip()
            c, t = rows.get(key, (0, 0.0))
            rows[key] = (c + int(m.group(1)), t + float(m.group(2)))
    return rows


UNIT = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
wbytes = {}
for l in open(info, errors="replace"):
    m = re.match(r"\s+(\S+\.weight|\S+)\s+.*?\s([\d.]+) (B|KiB|MiB|GiB)\s+@\d+", l)
    if m:
        wbytes[m.group(1)] = float(m.group(2)) * UNIT[m.group(3)]

g1, g512 = table(f"{res}/serve-prof-{tag}-g1.log"), table(f"{res}/serve-prof-{tag}-g512.log")
rec = json.loads(open(f"{res}/prof-{tag}-g512.jsonl").readline())
steps = rec["srv_decode_steps"]
prof_step = rec["srv_ms_per_decode_step"]


def cat(op):
    o = op.lower()
    if re.search(r"(?<![\w.])output\.weight", op) or "logits" in o or "lm_head" in o:  # not blk.N.attn_output.weight
        return "head"
    if re.search(r"blk\.\d+\.\S+\.weight", op) and not any(k in o for k in ("norm.weight", "conv1d", "ssm_ab", "ssm_a_log")):
        return "trunk GEMV"
    if any(k in o for k in ("gdn", "ssm", "conv", "delta", "recurr", "linear_attn")):
        return "GDN"
    if any(k in o for k in ("attn", "kv_", "kv ", "flash", "rope", "softmax", "paged", "sdpa")):
        return "attention"
    if "norm" in o:
        return "norms"
    return "other"


S, B, other = defaultdict(float), defaultdict(float), defaultdict(float)
ops = []
for key, (c, t) in g512.items():
    c0, t0 = g1.get(key, (0, 0.0))
    dc, dt = c - c0, t - t0
    if dc <= 0:
        continue
    k = cat(key)
    S[k] += dt / steps
    name, nb = None, None
    if k in ("trunk GEMV", "head"):
        w = re.search(r"((?:blk\.\d+\.)?\S*\.weight|output\.weight)", key)
        name = w.group(1) if w else None
        if name in wbytes:
            nb = wbytes[name] * dc / steps  # bytes read per step (an op called twice a step reads twice)
            B[k] += nb
    ops.append({"tag": tag, "op": key, "cat": k, "weight": name, "calls_per_step": round(dc / steps, 4),
                "ms_per_step": round(dt / steps, 5), "bytes_per_step": int(nb) if nb is not None else None})
    if k == "other":
        other[key.split()[0]] += dt / steps
tot = sum(S.values())
out = {"tag": tag, "decode_steps": steps, "profiled_step_ms": prof_step, "unprofiled_step_ms": unprof,
       "ms_per_step": {k: round(v, 3) for k, v in S.items()}, "ops_total_ms": round(tot, 3),
       "gaps_ms_profiled": round(prof_step - tot, 3) if prof_step else None,
       "gaps_ms_vs_unprofiled": round(unprof - tot, 3) if unprof else None,
       "bytes_per_step": {k: int(v) for k, v in B.items()},
       "GBps": {k: round(B[k] / (S[k] / 1e3) / 1e9, 1) for k in B if S[k] > 0},
       "other_top": dict(sorted(((k, round(v, 3)) for k, v in other.items()), key=lambda x: -x[1])[:8])}
print(f"{tag}: {steps} decode steps, profiled step {prof_step:.2f} ms" + (f", unprofiled {unprof:.2f} ms" if unprof else ""))
for k in ("trunk GEMV", "head", "GDN", "attention", "norms", "other"):
    gb = f"  {B[k] / 1e9:.3f} GB/step, {out['GBps'].get(k, 0):.0f} GB/s" if k in B else ""
    print(f"  {k:11} {S[k]:7.2f} ms/step{gb}")
print(f"  ops total   {tot:7.2f}   gaps (profiled) {out['gaps_ms_profiled']}   gaps (vs unprofiled) {out['gaps_ms_vs_unprofiled']}")
print("JSON " + json.dumps(out))
if ops_out:
    with open(ops_out, "w") as f:
        f.write(json.dumps({"tag": tag, "summary": out}) + "\n")
        for o in sorted(ops, key=lambda o: -o["ms_per_step"]):
            f.write(json.dumps(o) + "\n")
