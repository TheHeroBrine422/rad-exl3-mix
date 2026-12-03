# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""The settings file (config/v3.toml) and what a quant job derives from it.

settings_stamp(cfg): the codes stamp: sha256 of the canonical JSON of every section a quant job reads (meta, inputs, quant,
post minus SCALES), first 16 hex digits. A level's jobs all carry it; assembly refuses mixed stamps; level names carry it.
scales_stamp(cfg): the same over [post]'s SCALES sections (swj, healing): steps that run after assembly on fixed codes.
Changing them never invalidates a quant job; rxrun redoes only the level's swj pass + post apply (split: user 11-12).
quant_settings(cfg, K, codebook, key): the resolved per-tensor settings (ourq's arguments for that tensor).
Settings the engine reads per level: H_out between inputs.hout.apply_k_min and apply_k_max (hout_applies), the sub-1
input damping (quant.apply_sub1_damping: sigma_reg_in_sub1 for the layer-input group below K1), tile CD (tile_cd), the
two-sided LDLQ's form (inputs.hout.ldlq: dense, or w81's block-diagonal path "blocks"; hout_ldlq), the #117 residual
block order (quant.block_order: block_order)."""
import copy, hashlib, json, os

try:
    import tomllib
except ModuleNotFoundError:                  # python < 3.11
    tomllib = None

from . import qwen35

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "..", "config", "v3.toml")
STAMPED = ("meta", "inputs", "quant", "post")
SCALES = ("swj", "healing")      # [post] sections outside the codes stamp (C9 / asym stay in it: C9 runs inside the job)


def load(path=None):
    p = path or os.environ.get("RXQ_CONFIG") or DEFAULT
    if tomllib is None: raise SystemExit("rxq needs python >= 3.11 (tomllib) to read the settings file")
    with open(p, "rb") as f: cfg = tomllib.load(f)
    validate(cfg)
    cfg["_path"] = os.path.abspath(p)
    return cfg


def validate(cfg):
    q = cfg["quant"]; ho = cfg["inputs"]["hout"]
    assert q["out_scales"] == "always", "only out_scales = always is implemented (#48)"
    assert q["drift"] in ("interp", "exact", "measured")
    assert isinstance(q.get("scale_clamp", False), bool), "quant.scale_clamp: true | false"
    assert isinstance(q["refit"], bool) or q["refit"] in ("hout", "undamped", "hout+undamped"), \
        f"quant.refit: true | false | hout | undamped | hout+undamped, not {q['refit']!r} (rxq/refit.py)"
    assert cfg["inputs"]["hin"]["blend"] in ("none", "xcorp")
    assert ho["estimator"] in ("bn", "dy")
    assert ho["apply_k_min"] <= ho["apply_k_max"], "inputs.hout: apply_k_min > apply_k_max"
    assert ho.get("ldlq", "dense") in ("dense", "blocks"), f"inputs.hout.ldlq: dense | blocks, not {ho.get('ldlq')!r}"
    assert ho.get("schedule", "group") in ("group", "diag"), f"inputs.hout.schedule: group | diag, not {ho.get('schedule')!r}"
    bo = q.get("block_order")
    if bo is not None:
        from . import blkorder
        blkorder.check_order(bo["stored_order"])
    if q["codebook"].get("hash_codebook"): raise ValueError("#100 hash codebook switch: retired, the mad codebook is [quant.codebook.mad] (#177-03)")
    cbs = {r["codebook"] for r in q["codebook"]["by_level"]}
    assert cbs <= {"i8", "i4", "mul1", "mad"}, f"quant.codebook.by_level: unknown codebook in {sorted(cbs)}"
    if "mad" in cbs: mad_params(cfg)
    if cfg["post"]["healing"]["enable"]: raise ValueError("healing: not part of the pipeline yet (deferred, #89)")
    a = cfg["post"]["asym"]
    assert a["scope"] in ("per-mix", "per-level"), "post.asym.scope: per-mix | per-level"
    if a["enable"] and a["scope"] == "per-level":
        raise ValueError("post.asym: per-level writers next to siblings of another K fail (#111); per-mix only")
    c9 = cfg["post"]["c9"]
    assert set(c9["alpha"]) <= {"attn_o", "gdn_out", "down"}, c9["alpha"]
    assert 0 < c9["e_clip"] < 1


def _h(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def settings_stamp(cfg):
    body = {k: cfg[k] for k in STAMPED}
    body["post"] = {k: v for k, v in cfg["post"].items() if k not in SCALES}
    return _h(body)


def scales_stamp(cfg):
    return _h({k: cfg["post"].get(k) for k in SCALES})


def codebook_for(cfg, K):
    """the ladder planner's default codebook of level K (job specs carry their own)"""
    K = float(K)
    if K in cfg["quant"]["codebook"]["mul1_levels"]: return "mul1"
    for r in cfg["quant"]["codebook"]["by_level"]:
        if r["k_min"] <= K <= r["k_max"]: return r["codebook"]
    raise SystemExit(f"no [quant.codebook] range covers K{K} (mul1 levels retired 11-09: int8-only)")


MAD_FIXED = {"mask": 0x3F3F3F3F, "L": 16, "bias": 126}   # what tools/e3/exl3hash's kernels (cb_hash.cuh) and rxq/deq.py compute


def mad_params(cfg):
    """[quant.codebook.mad]'s (a, b): the mad code's multiplier and offset (#177-03). mask / L / bias must equal the
    kernels' fixed values (MAD_FIXED): another mask, state length or bias needs new kernels, not a settings edit."""
    m = cfg["quant"]["codebook"].get("mad")
    if m is None: raise SystemExit("codebook mad: the settings file has no [quant.codebook.mad] (a, b, mask, L, bias)")
    for k, v in MAD_FIXED.items():
        if m.get(k) != v: raise SystemExit(f"[quant.codebook.mad] {k} = {m.get(k)!r}: the kernels implement {v:#x} only")
    a, b = int(m["a"]), int(m["b"])
    if not (0 < a < 1 << 24 and 0 <= b < 1 << 32): raise SystemExit(f"[quant.codebook.mad] a / b out of range: {a:#x} {b:#x}")
    return a, b


def hout_applies(cfg, K):
    """H_out on for level K: the switch and apply_k_min <= K <= apply_k_max (H27: K >= 4 only, 11-07)"""
    ho = cfg["inputs"]["hout"]
    return bool(ho["enable"]) and ho["apply_k_min"] <= float(K) <= ho["apply_k_max"]


def tile_cd(cfg):
    """engine.setup's tile_cd argument: None or (sweeps, families, module path)"""
    cd = cfg["quant"]["tile_cd"]
    return (cd["sweeps"], list(cd["families"]), cd["module"]) if cd["enable"] else None


def hout_ldlq(cfg):
    """the two-sided LDLQ's form: None (dense, the 11-07 path) or w81's block-diagonal schedule "group" / "diag" (#115)"""
    ho = cfg["inputs"]["hout"]
    return ho.get("schedule", "group") if ho.get("ldlq", "dense") == "blocks" else None


def block_order(cfg):
    """engine.setup's block_order: None or the stored order of the residual 128-blocks (#117, quant.block_order)"""
    bo = cfg["quant"].get("block_order")
    return list(bo["stored_order"]) if bo and bo.get("enable") else None


def c9_injob(cfg, key, hin=None, wpre=None):
    """C9's alpha for KEY when its quant job computes the C9 scales (post.c9 on, the key a writer with alpha != 0, plain
    writers: no asym (then C9 runs per mix on the final writers against W F / G: rxq.post c9 --dn), no hin / wpre
    job); else None"""
    c9 = cfg["post"]["c9"]
    if not c9["enable"] or cfg["post"]["asym"]["enable"] or hin or wpre: return None
    fam = {"attn_output": "attn_o", "ssm_out": "gdn_out", "ffn_down": "down"}.get(qwen35.family(key))
    al = c9["alpha"].get(fam, 0.0) if fam else 0.0
    return float(al) if al else None


def quant_settings(cfg, K, codebook, key, seed_offset=0):
    """ourq.py's arguments for one tensor, resolved from the settings file. Keys mirror ourq's argparse names so a
    job's record reads like an ourq stamp (levelargs.py)."""
    q = cfg["quant"]
    _, _, _, hname, _ = qwen35.locate(key)
    inp = qwen35.is_input_group(hname)
    s = {"K": K, "codebook": codebook, "qtf2": q["qtf2"], "scaled_hessian": q["scaled_hessian"],
         "sigma_reg": q["sigma_reg"], "sigma_reg_in": q["sigma_reg_in"], "seed_offset": seed_offset,
         "drift": q["drift"], "block_trace": q["block_trace"], "refit": q["refit"]}
    if q.get("scale_clamp"): s["scale_clamp"] = True
    if q["apply_sub1_damping"] and float(K) < 1 and inp: s["sigma_reg_in"] = q["sigma_reg_in_sub1"]
    lo = q.get("lowest_level_damping")      # #114-02 (user 11-08): the lowest level wants sigma 0.2 for both groups
    if lo and lo.get("enable", True) and float(K) <= float(lo["k_max"]): s["sigma_reg"] = s["sigma_reg_in"] = float(lo["sigma"])
    if q["gain"] != 1.0: s["gain"] = q["gain"]
    if hout_applies(cfg, K):
        s["hout"] = cfg["inputs"]["hout"]["dir"]; s["sigma_reg_out"] = cfg["inputs"]["hout"]["sigma_reg_out"]
        if hout_ldlq(cfg): s["hout_blocks"] = hout_ldlq(cfg)
    cd = q["tile_cd"]
    if cd["enable"] and qwen35.family(key) in cd["families"] and float(K) <= cd["k_max"]:
        s["tile_cd"] = cd["sweeps"]
    if block_order(cfg) is not None and qwen35.family(key) in qwen35.READERS: s["block_order"] = True
    return s


def with_overrides(cfg, **kv):
    """a copy with dotted-path overrides, e.g. with_overrides(cfg, **{"inputs.hout.enable": True})"""
    c = copy.deepcopy(cfg)
    for path, v in kv.items():
        d = c
        *head, last = path.split(".")
        for h in head: d = d[h]
        assert last in d, f"unknown setting {path}"
        d[last] = v
    validate(c)
    return c
