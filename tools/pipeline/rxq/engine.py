# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""exllamav3's quantizer, set up exactly as rad-exl3-mix tools/quantize/ourq.py sets it up (ported verbatim, same order):

1. block_trace -> 1.0 unless block_trace = true (it only feeds a logged proxy the refit overwrites: output-neutral)
2. refit_scales wrapped: empty the cache and warm the refit kernels first; with RXQ_REFIT_CPU_FALLBACK=1 (or ourq's
   OURQ_REFIT_CPU_FALLBACK=1) an out-of-memory refit runs on the CPU in fp32 (small cards, 27B down_proj)
3. LDLQ drift interpolated log-linearly between exllamav3's table points (drift = "interp"; "exact" = the lookup)
4. kernel swaps: exl3frac (fractional rates), exl3cb (rounded codebooks), exl3frac2 (qtf2), exl3hash (the mad codebook:
   exl3cb + exl3frac2 with the hash decode, #177-03), all from rad-exl3-mix tools/e3/ built at run time against the fork's
   exllamav3_ext sources
5. optional: tile coordinate descent (rxq/tilecd.py: w50's module merged, plus the H_out objective), the gain wrapper
6. optional (#117, quant.block_order): the residual readers' LDLQ visits their input 128-blocks in a stored order
   (rxq/blkorder.py, route B of w84), installed after tile CD so it wraps tile CD's wrappers too
7. rxq/refit.py (#138 / #139), installed last: the refit mode (quant.refit, per tensor) around the wrapped refit_scales
   and the per-tensor diagnostics (outermost on ldlq / ldlq_2hess); a pass-through outside quant.quantize_tensor
CPU (TEST ONLY): device "cpu" with RXQ_CPU_STANDIN=1 (opt-in; without it a CPU device takes the normal path) loads the fork's quantize.py with rxq/cpukern.py's stand-in kernels
(greedy trellis encoder) instead of the run-time builds; its results carry another code stamp and never enter a level.

Paths (env): RXQ_RXM = rad-exl3-mix checkout (default: the checkout this package lives in), RXQ_EXL3_SRC = the fork's
exllamav3_ext source dir (ourq's --frac-ext). tile_cd = (sweeps, families[, module path]): the path loads another
tilecd.py instead of rxq's (settings quant.tile_cd.module; comparisons against the research copy only).
setup() is idempotent per (codebook, qtf2, drift, block_trace, tile_cd) and refuses a second, different setup in one
process (the swaps are global to the exllamav3 module)."""
import glob, hashlib, math, os, sys

import torch

_STATE = {}


def rxm_root():
    return os.environ.get("RXQ_RXM", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))


def exl3_src():
    s = os.environ.get("RXQ_EXL3_SRC")
    if not s: raise SystemExit("RXQ_EXL3_SRC: the exllamav3 fork's exllamav3_ext source dir (ourq --frac-ext)")
    return s


def _warm_refit(dev_):
    if torch.device(dev_).type == "cpu": return
    t = torch.rand(4, 4, device=dev_) + torch.eye(4, device=dev_)
    r = torch.linalg.solve(t, torch.ones(4, device=dev_))
    r = torch.where(torch.isfinite(r) & (r > 0), r, torch.ones_like(r)); _ = (t.diagonal().mean(), (t * t).sum(0), t @ t.T)
    torch.cuda.synchronize(dev_)


def _kernel_dirs():
    e3 = os.path.join(rxm_root(), "tools", "e3")
    return {m: os.path.join(e3, m) for m in ("exl3frac", "exl3cb", "exl3frac2", "exl3hash")}   # exl3hash: mad (#177-03)


MEASURED_DRIFT = {0.125: 1.348, 0.25: 1.342, 0.375: 1.245, 0.5: 1.184, 0.625: 1.142, 0.75: 1.114, 0.875: 1.092, 1: 1.089}


def setup(device, codebook="i8", qtf2=True, drift="interp", block_trace=False, tile_cd=None, frac=True, block_order=None,
          mad=None):
    """returns the exllamav3 quantize module, patched. tile_cd: None or (sweeps, families list[, module path]);
    block_order: None or the stored order of the 40 residual 128-blocks (#117); mad: (a, b) of the mad codebook
    (config.mad_params; required with codebook "mad", #177-03)"""
    assert (codebook == "mad") == (mad is not None), f"codebook {codebook}: mad (a, b) {mad} (needed with mad, only with mad)"
    cpu = torch.device(device).type == "cpu" and os.environ.get("RXQ_CPU_STANDIN") == "1"   # the stand-in: opt-in only
    key = (codebook, bool(qtf2), drift, bool(block_trace), None if tile_cd is None else (tile_cd[0], tuple(tile_cd[1]), *tile_cd[2:]),
           bool(frac), None if block_order is None else tuple(block_order), cpu, None if mad is None else tuple(mad))
    if _STATE.get("key") is not None:
        if _STATE["key"] != key: raise RuntimeError(f"engine already set up as {_STATE['key']}, asked for {key}: one setup a process")
        _STATE["dev"][0] = device
        return _STATE["Q"]
    if cpu:                                              # TEST ONLY: the stand-in kernels (rxq/cpukern.py)
        from . import cpukern
        Q = cpukern.load(os.path.dirname(os.path.dirname(os.path.abspath(exl3_src()))))
    else:
        import exllamav3.modules.quant.exl3_lib.quantize as Q
    dev = [device]
    if not block_trace: Q.block_trace = lambda A, B, block_size=1024: 1.0
    orig_refit = Q.refit_scales

    def _refit(*args, **kw):
        torch.cuda.empty_cache(); _warm_refit(dev[0]); torch.cuda.empty_cache()
        try:
            return orig_refit(*args, **kw)
        except torch.OutOfMemoryError:
            if not (os.environ.get("RXQ_REFIT_CPU_FALLBACK") or os.environ.get("OURQ_REFIT_CPU_FALLBACK")): raise
            torch.cuda.empty_cache(); print("refit_scales: OOM on the card, refit on the CPU", flush=True)
            mv = lambda x, d: x.to(d) if torch.is_tensor(x) else x
            r = orig_refit(*[mv(x, "cpu") for x in args], **{k: mv(v, "cpu") for k, v in kw.items()})
            return tuple(mv(x, dev[0]) for x in r) if isinstance(r, tuple) else mv(r, dev[0])
    Q.refit_scales = _refit
    if drift in ("interp", "measured"):
        # "measured" (#141-01, w107): the LDLQ drift measured at every sub-1 level (w100 / w107 proxy, 27 tensors x 2,
        # geo mean of d_all) replaces the flat 1.08 below K1 and exllamav3's K1 point; K >= 1.5 unchanged
        _DT = sorted({**Q.LDLQ_DRIFT, **(MEASURED_DRIFT if drift == "measured" else {}), 4: 1.0}.items())

        def _drift(K):
            K = float(K)
            if K in dict(_DT): return dict(_DT)[K]
            if K <= _DT[0][0]: return _DT[0][1]
            if K >= _DT[-1][0]: return 1.0
            (k0, d0), (k1, d1) = next((p, q) for p, q in zip(_DT, _DT[1:]) if p[0] < K < q[0])
            return math.exp(math.log(d0) + (math.log(d1) - math.log(d0)) * (K - k0) / (k1 - k0))
        Q.ldlq_drift = _drift
    kd = _kernel_dirs()
    if cpu:
        from . import cpukern
        assert codebook in ("mul1", "i8", "i4", "mad") and (qtf2 or codebook == "mul1"), f"cpu stand-in: codebook {codebook} qtf2 {qtf2}"
        cpukern.install(Q, codebook)
        frac = False                                     # no run-time builds
    if frac:
        sys.path.insert(0, kd["exl3frac"]); import exl3frac
        exl3frac.install(exl3_src())
    if codebook == "mad" and not cpu:                    # #177-03: exl3hash (exl3cb i8 + exl3frac2 mul1, EXL3_CB_HASH), A / B
        assert frac and qtf2, "the mad codebook: exl3hash's exl3cb + exl3frac2 builds (frac + qtf2)"   # from the settings
        sys.path.insert(0, kd["exl3hash"]); import exl3hash
        exl3hash.install(exl3_src(), qtf2, a=mad[0], b=mad[1])
    elif codebook != "mul1" and not cpu:
        assert frac, "a rounded codebook needs the frac kernels (ourq: --codebook needs --frac-ext)"
        sys.path.insert(0, kd["exl3cb"]); import exl3cb
        exl3cb.install(exl3_src(), codebook)
    if qtf2 and not cpu and codebook != "mad":           # i4: w53's qtf2-i4.patch (exl3frac2 "i4" variant, 11-07)
        assert frac and codebook in ("mul1", "i8", "i8c", "i4"), "qtf2 needs the frac kernels and the mul1, i8, i8c or i4 codebook"
        sys.path.insert(0, kd["exl3frac2"]); import exl3frac2
        exl3frac2.install(exl3_src(), codebook)
    tcd = None
    if tile_cd is not None:                              # rxq's own (merged 11-07, H_out-aware); a module path = another copy
        mod = tile_cd[2] if len(tile_cd) > 2 else ""     # (comparisons: the research module tools/e3/tilecd/tilecd.py)
        if mod:
            import importlib.util
            sp = importlib.util.spec_from_file_location("tilecd_ext", mod)
            tcd = importlib.util.module_from_spec(sp); sp.loader.exec_module(tcd)
        else:
            from . import tilecd as tcd
        tcd.install(Q, int(tile_cd[0]), ",".join(tile_cd[1]))
    if block_order is not None:                          # after tile CD: its wrappers run inside the permutation
        from . import blkorder
        blkorder.install(Q, block_order)
    from . import refit
    refit.install(Q)                                     # last: outside every other wrapper
    _warm_refit(device)                                  # load the refit kernels while VRAM is empty (ourq does it here)
    _STATE.update(key=key, Q=Q, dev=dev, tilecd=tcd, gain=[1.0])
    return Q


def set_gain(Q, g):
    """ourq --gain: a multiplier on exllamav3's g_scale for the next tensor (wrapper installed on first use)"""
    if g != 1.0 and not getattr(Q.g_scale_gss, "_rxq_gain", False):
        orig = Q.g_scale_gss

        def _gss(*x, **k):
            g_, m_ = orig(*x, **k); return g_ * _STATE["gain"][0], m_
        _gss._rxq_gain = True
        Q.g_scale_gss = _gss
    _STATE["gain"][0] = g


def tilecd():
    return _STATE.get("tilecd")


def _hipify_output(name):
    """files torch's hipify writes next to the sources on a ROCm build (x.hip, x_hip.cuh / .cpp / .h / .hpp, cuda_* -> hip_*):
    no tracked source of the fork or of rad-exl3-mix's kernel dirs has "hip" in its name (checked 11-08, w92)"""
    return name.endswith(".hip") or "_hip." in name or name.startswith("hip_")


def code_stamp(Q):
    """hash of the code that decides the results: rxq's own modules, exllamav3's quantize.py, the kernel sources
    (the fork's exllamav3_ext and rad-exl3-mix's run-time builds) and tilecd.py if installed"""
    h = hashlib.sha256(); files = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.py")))
    files.append(Q.__file__)
    src = os.environ.get("RXQ_EXL3_SRC")
    if src: files += sorted(f for e in ("cu", "cuh", "cpp", "h", "py") for f in glob.glob(f"{src}/**/*.{e}", recursive=True))
    for d in _kernel_dirs().values():                 # sources only (w116 11-12: .md / bench / data files moved the stamp)
        files += sorted(f for e in ("cu", "cuh", "cpp", "h", "hip", "py") for f in glob.glob(os.path.join(d, f"*.{e}")))
    t = tilecd()
    if t is not None and not t.__file__.startswith(os.path.dirname(os.path.abspath(__file__))): files.append(t.__file__)
    for f in files:
        if _hipify_output(os.path.basename(f)): continue    # ROCm build outputs (w92): the same code must stamp alike on CUDA
        if os.path.isfile(f) and not f.endswith(".pyc"): h.update(os.path.basename(f).encode()); h.update(open(f, "rb").read())
    if kernels(Q) != "gpu": h.update(kernels(Q).encode())          # the CPU stand-in never shares a stamp with a real run
    return h.hexdigest()[:16]


def kernels(Q):
    """"gpu" (the real kernels) or "cpu-standin" (rxq/cpukern.py, test only)"""
    return getattr(Q, "_rxq_kernels", "gpu")
