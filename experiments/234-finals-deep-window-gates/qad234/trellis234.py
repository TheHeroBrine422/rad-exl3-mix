# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""trellis234.py -- the EXL3-V3 tile trellis (rxq.deq's ring: 16x16 tiles, tail-biting ring of 16 K bits, fractional K by the
1/16 step pattern, sub-1 salt) as states <-> words, and a weighted tile-local Viterbi on the GPU (Triton) for #225 (w234):

  states(tr, K)            trellis int16 [kt, nt, 16 K] -> the 16-bit window state of each ring position, int64 [kt nt, 256]
  words(st, K)             the inverse: states [B, 256] -> int16 [B, 16 K] (bit for bit the stored words for a decoded tile)
  viterbi(x, w, cb, K, c)  per tile b: the state path minimising sum_i w[b, i] (x[b, i] - cb[state_i ^ salt_i])^2 over ring
                           positions i (x, w in ring order), tail-biting with the wrap bits fixed: state_0 >> D(0) == c[b] ==
                           state_255 & (0xFFFF >> D(0)) (c = the old path's wrap bits, so the old path is always feasible)

Ring position i holds tile element elem[i] (rxq.deq.ring_plan: element r * 16 + c, r = k index in the tile); state_i =
((state_{i-1} << D(i)) | D(i) new bits) & 0xFFFF; the ring's bits [S(i) - D(i), S(i)) are state_i's low D(i) bits.
Exact Viterbi (fp32 costs) given the wrap constraint; no LDLQ feedback (tiles are independent).
CLI test: python3 trellis234.py LEVEL KEY [--tiles N] (round trip states -> words on a real tensor; Viterbi on its own decoded
values reproduces them exactly; a noisy target's path cost <= the old path's)."""
import os, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("QAD_PIPELINE", os.path.join(HERE, "..", "..", "..", "tools", "pipeline")))
from rxq import deq  # noqa: E402

BIG = 1.0e30


def ring(K):
    """(D [256] bits per ring position, elem [256] tile element of each position, salt [256], R ring bits)"""
    ka, mask = deq.ka_mask(K)
    D = np.array([ka + ((mask >> (i & 15)) & 1) for i in range(256)], np.int64)
    nw, w0, w1, sh, salt, elem = deq.ring_plan(K)
    return D, np.asarray(elem, np.int64), np.asarray(salt, np.int64), int(D.sum())


def states(tr, K):
    """trellis int16 [kt, nt, 16 K] -> states int64 [kt * nt, 256] (ring order), as deq.decode_hat reads them (before the salt)"""
    kt, nt, words_ = tr.shape
    nw, w0, w1, sh, salt, inv = deq.plan(K, tr.device)
    hi_s = (sh - 32).clamp(min=0); lo_l = (32 - sh).clamp(min=0); lo_r = sh.clamp(max=31); big = sh >= 32
    u = tr.reshape(kt * nt, words_).to(torch.int64) & 0xFFFF
    w = u[:, 0::2] | (u[:, 1::2] << 16)
    a, b = w[:, w0], w[:, w1]
    v = torch.where(big, a >> hi_s, (a << lo_l) | (b >> lo_r))
    return v & 0xFFFF


def words(st, K):
    """states int64 [B, 256] -> int16 [B, 16 K]: ring bit p (MSB first in 32-bit word p >> 5) from the state that brought it"""
    D, _, _, R = ring(K)
    dev = st.device
    B = st.shape[0]
    S = np.cumsum(D)
    pos, src, sft = [], [], []
    for i in range(256):
        for j in range(D[i]):                                   # bit j of the D(i) new bits, MSB first: ring position S(i) - D(i) + j
            pos.append(S[i] - D[i] + j); src.append(i); sft.append(D[i] - 1 - j)
    pos = np.asarray(pos); assert sorted(pos.tolist()) == list(range(R)), "ring bits not covered once"
    order = np.argsort(pos)
    src_t = torch.from_numpy(np.asarray(src)[order]).to(dev); sft_t = torch.from_numpy(np.asarray(sft)[order]).to(dev)
    bits = (st[:, src_t] >> sft_t) & 1                          # [B, R] in ring order
    bits = bits.view(B, R // 32, 32)
    wd = (bits << torch.arange(31, -1, -1, device=dev)).sum(-1)            # u32 words as int64
    lo, hi = wd & 0xFFFF, (wd >> 16) & 0xFFFF
    out = torch.stack([lo, hi], -1).view(B, R // 16)
    return torch.where(out >= 32768, out - 65536, out).to(torch.int16)


_K = {}


def _kernels():
    if _K: return _K
    import triton, triton.language as tl

    @triton.jit
    def step(cprev, cnew, bp, cb, x, w, i, salt, D: tl.constexpr, BLOCK: tl.constexpr):
        """one ring step for every tile: cnew[s'] = min_t cprev[t << (16 - D) | s' >> D] + w (x - cb[s' ^ salt])^2; bp[p] = argmin t"""
        blk = tl.program_id(0); tile = tl.program_id(1).to(tl.int64)
        s = blk * BLOCK + tl.arange(0, BLOCK)
        base = tile * 65536
        xv = tl.load(x + tile * 256 + i); wv = tl.load(w + tile * 256 + i)
        c = tl.load(cb + (s ^ salt))
        d = xv - c
        e = wv * d * d
        if D == 0:
            tl.store(cnew + base + s, tl.load(cprev + base + s) + e)
        else:
            p = s >> D
            best = tl.load(cprev + base + p)
            arg = tl.zeros([BLOCK], dtype=tl.int32)
            for t in tl.static_range(1, 1 << D):
                v = tl.load(cprev + base + (t << (16 - D)) + p)
                m = v < best
                best = tl.where(m, v, best); arg = tl.where(m, t, arg)
            tl.store(cnew + base + s, best + e)
            tl.store(bp + tile * (65536 >> D) + p, arg.to(tl.uint8), mask=(s & ((1 << D) - 1)) == 0)

    @triton.jit
    def first(cnew, cb, x, w, c, salt, D: tl.constexpr, BLOCK: tl.constexpr):
        blk = tl.program_id(0); tile = tl.program_id(1).to(tl.int64)
        s = blk * BLOCK + tl.arange(0, BLOCK)
        xv = tl.load(x + tile * 256); wv = tl.load(w + tile * 256); cc = tl.load(c + tile)
        d = xv - tl.load(cb + (s ^ salt))
        tl.store(cnew + tile * 65536 + s, tl.where((s >> D) == cc, wv * d * d, 1.0e30))

    _K["step"], _K["first"] = step, first
    return _K


def viterbi(x, w, cb, K, c, block=1024):
    """x, w f32 [B, 256] (ring order) on a card, cb f32 [65536], c int64 [B] (wrap bits) -> (states int64 [B, 256], path cost f32 [B])"""
    kk = _kernels()
    D, _, salt, _ = ring(K)
    B = x.shape[0]; dev = x.device
    x = x.contiguous().float(); w = w.contiguous().float(); cb = cb.contiguous().float(); c = c.contiguous().to(torch.int64)
    ca = torch.empty(B, 65536, device=dev); cn = torch.empty_like(ca)
    bps = [None] * 256
    grid = (65536 // block, B)
    kk["first"][grid](ca, cb, x, w, c, int(salt[0]), D=int(D[0]), BLOCK=block)
    for i in range(1, 256):
        d = int(D[i])
        bp = torch.empty(B, 65536 >> d, dtype=torch.uint8, device=dev) if d else None
        kk["step"][grid](ca, cn, bp if bp is not None else ca, cb, x, w, i, int(salt[i]), D=d, BLOCK=block)
        bps[i] = bp; ca, cn = cn, ca
    d0 = int(D[0])
    s = torch.arange(65536, device=dev)
    ok = (s[None, :] & (0xFFFF >> d0)) == c[:, None]
    cost, last = torch.where(ok, ca, torch.full_like(ca, BIG)).min(1)
    st = torch.empty(B, 256, dtype=torch.int64, device=dev); st[:, 255] = last
    ar = torch.arange(B, device=dev)
    for i in range(255, 0, -1):
        d = int(D[i]); si = st[:, i]
        if d == 0: st[:, i - 1] = si; continue
        p = si >> d
        t = bps[i][ar, p].to(torch.int64)
        st[:, i - 1] = (t << (16 - d)) | p
    return st, cost


def values(st, cb, K):
    """states [B, 256] -> codebook values [B, 256] (ring order, salt applied)"""
    _, _, salt, _ = ring(K)
    return cb[st ^ torch.from_numpy(salt).to(st.device)]


def wrap_bits(st, K):
    D, _, _, _ = ring(K)
    return st[:, 255] & (0xFFFF >> int(D[0]))


def tiles_ring(W, K):
    """W [k, n] (code domain, rows = k) -> [kt * nt, 256] in ring order (tile (kt, nt) row-major, as the trellis' tile order)"""
    _, elem, _, _ = ring(K)
    k, n = W.shape
    t = W.reshape(k // 16, 16, n // 16, 16).permute(0, 2, 1, 3).reshape(-1, 256)
    return t[:, torch.from_numpy(elem).to(W.device)]


def untile_ring(T, K, k, n):
    """inverse of tiles_ring"""
    _, elem, _, _ = ring(K)
    out = torch.empty_like(T)
    out[:, torch.from_numpy(elem).to(T.device)] = T
    return out.reshape(k // 16, n // 16, 16, 16).permute(0, 2, 1, 3).reshape(k, n)


def _test(level, key, ntiles):
    import time
    lev = deq.Level(level, "cpu")
    raw = lev.raw(key); tr = raw["trellis"].cuda(); K = tr.shape[2] / 16
    table = torch.from_numpy(deq.lut(lev.codebook)).cuda()
    st = states(tr, K)
    wb = words(st, K)
    assert torch.equal(wb, tr.reshape(-1, tr.shape[2])), "states -> words is not the stored trellis"
    print(f"{key}: K {K}, {st.shape[0]} tiles: states -> words round trip bit for bit")
    W = deq.decode_hat(tr, K, table)
    assert torch.equal(untile_ring(values(st, table, K), K, *W.shape), W), "ring values != decode_hat"
    assert torch.equal(tiles_ring(W, K), values(st, table, K)), "tiles_ring"
    sel = torch.randperm(st.shape[0], generator=torch.Generator().manual_seed(0))[:ntiles].cuda()
    xv = values(st[sel], table, K); w = torch.rand_like(xv) + 0.5
    torch.cuda.synchronize(); t0 = time.time()
    s2, cost = viterbi(xv, w, table, K, wrap_bits(st[sel], K))
    torch.cuda.synchronize(); dt = time.time() - t0
    v2 = values(s2, table, K)
    print(f"viterbi on own values: {ntiles} tiles in {dt:.2f} s ({ntiles / dt:.0f} tiles/s), max cost {float(cost.max()):.3g}, "
          f"values equal {bool(torch.equal(v2, xv))}, states equal {float((s2 == st[sel]).all(1).float().mean()):.3f} of tiles")
    assert torch.equal(v2, xv)
    tw = words(s2, K); st3 = states(tw.view(-1, 1, tw.shape[1]), K)
    assert torch.equal(st3, s2), "new path's words do not decode to its states"
    xn = xv + torch.randn_like(xv) * xv.std() * 0.2
    s4, c4 = viterbi(xn, w, table, K, wrap_bits(st[sel], K))
    c_old = (w * (xn - xv) ** 2).sum(1); c_new = (w * (xn - values(s4, table, K)) ** 2).sum(1)
    assert torch.allclose(c_new, c4, rtol=1e-4, atol=1e-3), (c_new[:4], c4[:4])
    print(f"noisy target: new path cost <= old in {float((c_new <= c_old * (1 + 1e-6)).float().mean()):.4f} of tiles, "
          f"mean cost new / old {float(c_new.mean() / c_old.mean()):.4f}, tiles changed {float((s4 != st[sel]).any(1).float().mean()):.3f}")
    assert bool((c_new <= c_old * (1 + 1e-5) + 1e-3).all())
    print("TEST OK")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("level"); ap.add_argument("key"); ap.add_argument("--tiles", type=int, default=2048)
    a = ap.parse_args(); _test(a.level, a.key, a.tiles)
