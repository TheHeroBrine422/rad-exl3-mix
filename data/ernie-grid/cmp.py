import sys, numpy as np
sys.path.insert(0, "/tmp/erniechk-scripts")
from rr import get
IDX = CACHE = "/tmp/erniechk"
R4, R8, RB = "ERNIE-5.5-Flash-Preview", "ERNIE-5.5-Flash-Preview-FP8", "ERNIE-5.5-Flash-Preview-BF16"
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)

def bf16(b): return (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32)
def e4m3(b):
    u = np.frombuffer(b, np.uint8).astype(np.int32); s = np.where(u & 0x80, -1., 1.)
    e = (u >> 3) & 15; m = u & 7
    v = np.where(e == 0, m / 8. * 2. ** -6, (1 + m / 8.) * 2. ** (e - 7.)); v[(u & 0x7f) == 0x7f] = np.nan
    return (s * v).astype(np.float32)
def tobf16(x):  # round-to-nearest-even f32 -> bf16 -> f32
    u = x.astype(np.float32).view(np.uint32); u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000
    return u.view(np.float32)

def mxfp4(name, lowfirst):
    _, sh, w = get(R4, name + ".weight", IDX, CACHE); _, ssh, sc = get(R4, name + ".weight_scale_inv", IDX, CACHE)
    p = np.frombuffer(w, np.uint8).reshape(sh)
    lo, hi = E2M1[p & 15], E2M1[p >> 4]
    q = np.stack([lo, hi] if lowfirst else [hi, lo], -1).reshape(sh[0], sh[1] * 2)
    s = 2. ** (np.frombuffer(sc, np.uint8).astype(np.float32) - 127).reshape(ssh)
    return q * np.repeat(s, 32, 1)
def fp8blk(repo, name):
    _, sh, w = get(repo, name + ".weight", IDX, CACHE); _, ssh, sc = get(repo, name + ".weight_scale_inv", IDX, CACHE)
    s = np.frombuffer(sc, np.float32).reshape(ssh)
    return e4m3(w).reshape(sh) * np.repeat(np.repeat(s, 128, 0), 128, 1)[:sh[0], :sh[1]]
def bf(name):
    _, sh, w = get(RB, name + ".weight", IDX, CACHE); return bf16(w).reshape(sh)
def rep(tag, a, b):
    d = a - b; ex = np.mean(a == b)
    print(f"  {tag:28s} exact {ex*100:7.3f}%  rel-rms {np.sqrt(np.mean(d*d)/np.mean(b*b)):.3e}  max|d| {np.abs(d).max():.3e}")
def ongrid(w):  # are 32-blocks of w exactly E2M1 x 2^k ?
    blk = w.reshape(w.shape[0], -1, 32); amax = np.abs(blk).max(-1, keepdims=True)
    ok = []
    for k in range(-2, 3):  # scale such that max maps to 6 / 4 / 3 ...: try exponent around floor(log2(amax/6))
        s = 2. ** (np.floor(np.log2(np.maximum(amax, 1e-30) / 6)) + k)
        r = blk / s; ok.append(np.all(np.isin(r, E2M1), -1))
    return np.mean(np.any(np.stack(ok), 0))

for L in sys.argv[1:]:
    print("layer", L)
    ex = f"model.layers.{L}.block_sparse_moe.experts.7.w1"
    b = bf(ex); print("  bf16 expert 32-blocks on E2M1 grid:", f"{ongrid(b)*100:.2f}%")
    for lf in (True, False):
        rep(f"mxfp4({'lo' if lf else 'hi'}first) vs bf16", mxfp4(ex, lf), b)
    f8 = fp8blk(R8, ex); rep("fp8repo expert vs bf16", f8, b); rep("tobf16(fp8repo) vs bf16", tobf16(f8), b)
    rep("fp8repo vs mxfp4(lo)", f8, mxfp4(ex, True))
    for nm in (f"model.layers.{L}.block_sparse_moe.shared_experts.w1", f"model.layers.{L}.self_attn.linear_q_down_proj"):
        b = bf(nm); a4 = fp8blk(R4, nm); a8 = fp8blk(R8, nm)
        print(" ", nm.split(".", 3)[-1]); rep("default vs fp8repo", a4, a8); rep("tobf16(fp8) vs bf16", tobf16(a8), b)

def rtn_mx(w, mode):
    blk = w.reshape(w.shape[0], -1, 32); amax = np.abs(blk).max(-1, keepdims=True)
    if mode == "ocp":   e = np.floor(np.log2(np.maximum(amax, 1e-30))) - 2          # OCP MX spec: 2^(floor(log2 amax) - emax_elem)
    else:               e = np.ceil(np.log2(np.maximum(amax, 1e-30) / 6))          # ceil(amax/6): no clipping
    s = 2. ** e; r = np.clip(blk / s, -6, 6)
    g = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    a = np.abs(r)[..., None]; i = np.argmin(np.abs(a - g) + (np.abs(a - g) == np.abs(a - g).min(-1, keepdims=True)) * 0, -1)
    # nearest with ties-to-even on the code index
    d = np.abs(a - g); m = d.min(-1, keepdims=True); tie = (d == m)
    i = np.where(tie.sum(-1) > 1, np.argmax(tie & (np.arange(8) % 2 == 0), -1), np.argmin(d, -1))
    return (np.sign(r) * g[i] * s).reshape(w.shape)
def rtn_fp8(w):
    out = np.empty_like(w); R, C = w.shape
    for i in range(0, R, 128):
        for j in range(0, C, 128):
            blk = w[i:i+128, j:j+128]; s = np.float32(np.abs(blk).max() / 448.)
            out[i:i+128, j:j+128] = e4m3_round(blk / s) * s
    return out
_tab = None
def e4m3_round(x):
    global _tab
    if _tab is None:
        t = e4m3(np.arange(256, dtype=np.uint8).tobytes()); _tab = np.unique(t[~np.isnan(t)])
    i = np.clip(np.searchsorted(_tab, x), 1, len(_tab) - 1); lo, hi = _tab[i - 1], _tab[i]
    return np.where(np.abs(x - lo) <= np.abs(hi - x), lo, hi)
print("RTN from bf16:")
for L in sys.argv[1:]:
    ex = f"model.layers.{L}.block_sparse_moe.experts.7.w1"; b = bf(ex); m4 = mxfp4(ex, True)
    for mode in ("ocp", "ceil"): rep(f"L{L} rtn_mx[{mode}](bf16) vs mxfp4", rtn_mx(b, mode), m4)
    rep(f"L{L} rtn_fp8(bf16) vs fp8repo", rtn_fp8(b), fp8blk(R8, ex))
    nm = f"model.layers.{L}.self_attn.linear_q_down_proj"; rep(f"L{L} rtn_fp8(bf16) q_down", rtn_fp8(bf(nm)), fp8blk(R8, nm))
