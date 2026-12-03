#!/usr/bin/env python3
"""w250lib.py -- trainable format fields on the w06-heal harness (w250; README.md).

Student = heal.Student (the bf16 0.8B with the --save-wq weights substituted, every trunk linear wrapped as
y = c * (W_q (r * x)), scales r / c + q/k/final norms trainable as in w06 = arm 0) plus optional extra fields per linear:

  lut    W -> W + sig * interp(u)(W)     256 knots over [-max|W|, max|W|], u = 0 at init (identity)       ~0 bytes
  mono   W -> piecewise-linear monotone  16 knots, knot outputs y_k = y_0 + sum_{j<k} dx softplus(theta_j), identity init
  gs     W -> W * exp(s)                  s[out, in/128] per 128-weight input group, 0 at init                 0.0625 bpw (8-bit log scales)
  lr     y += (sig / sqrt(r)) (x B^T) A^T rank 16, A = 0 at init, B ~ N(0, 1)                                  fp16 r (in + out) / (in out)
  zp     W -> W + sig * z[row] (per-row additive weight offset): y += sig z (sum_i (r x)_i)               out values
  bias   y += sigma_y * beta[out] (per-output bias, #120-03)                                                  out values

Units: sig = std of the tensor's weights, sigma_y = the linear's output rms (measured on a few windows), so one Adam lr
fits all fields. Every field is the identity at init (the identity check compares logits bit for bit with the plain
substituted model). The weight transforms run in fp32 and are cast to bf16 (as evalq casts the f16 wq): the deployed
student is the bf16-rounded W_eff, the same for every arm.
"""
import json, math, os, sys, time, types, zlib
import numpy as np, torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "089-frozen-code-healing", "w06-heal"))
import heal                      # noqa: E402  (data, loss, Student, eval_kl, lr schedule: unchanged)
from torch.utils.checkpoint import checkpoint  # noqa: E402,F401

P2B = heal.P2B
sys.path.insert(0, P2B)

# trust clamps (safety nets on the unit-scale parameters; Adam steps are ~lr, so these rarely bind)
TRUST = {"D": 1e9, "u": 2.0, "th": 1.5, "o": 2.0, "s": 0.3, "A": 5.0, "B": 1e9, "z": 2.0, "beta": 3.0}
LR_MULT = {}                     # per field lr multiplier (default 1)
ARMS = ("lut", "mono", "gs", "lr", "zp", "bias")


class PWL(torch.autograd.Function):
    """out = y[idx] (1 - fr) + y[idx + 1] fr for fixed idx / fr (the weights are frozen): backward by bincount"""
    @staticmethod
    def forward(ctx, y, idx, fr):
        ctx.save_for_backward(idx, fr); ctx.K = y.shape[0]
        i = idx.long(); return y[i] * (1 - fr) + y[i + 1] * fr

    @staticmethod
    def backward(ctx, go):
        idx, fr = ctx.saved_tensors; K = ctx.K
        i = idx.reshape(-1).long(); g = go.reshape(-1).float(); f = fr.reshape(-1)
        gy = torch.bincount(i, weights=g * (1 - f), minlength=K) + torch.bincount(i + 1, weights=g * f, minlength=K + 1)[:K]
        return gy.to(go.dtype), None, None


def _grid(W, nk):
    """knot cell of every weight on nk equally spaced knots over [-m, m]: (m, idx int32, fr fp32)"""
    m = float(W.abs().max()); pos = ((W.float() / m + 1) * 0.5 * (nk - 1)).clamp(0, nk - 1)
    idx = pos.floor().clamp(max=nk - 2); return m, idx.to(torch.int16), (pos - idx)


class Fields:
    """the extra fields of one linear; .params = {name: Parameter}"""
    def __init__(self, m, kinds, dev, rank=16, nk_lut=256, nk_mono=16):
        W = m.weight; self.kinds = kinds; self.params = {}
        self.sig = float(W.float().std()); self.out, self.inn = W.shape
        self.order = [k for k in ("lut", "mono", "gs") if k in kinds]
        P = lambda *shape, init=0.0: torch.nn.Parameter(torch.full(shape, float(init), device=dev))
        if "lut" in kinds:
            self.lut_m, self.lut_idx, self.lut_fr = _grid(W, nk_lut); self.params["u"] = P(nk_lut)
        if "mono" in kinds:
            self.mono_m, self.mono_idx, self.mono_fr = _grid(W, nk_mono)
            self.params["th"] = P(nk_mono - 1, init=math.log(math.e - 1)); self.params["o"] = P(1)
            self.sp0 = float(F.softplus(self.params["th"][0]))
        if "gs" in kinds:
            assert self.inn % 128 == 0
            self.params["s"] = P(self.out, self.inn // 128)
        if "lr" in kinds:
            g = torch.Generator(device="cpu").manual_seed(zlib.crc32(m._key.encode()))
            self.params["A"] = P(self.out, rank); self.rank = rank
            self.params["B"] = torch.nn.Parameter(torch.randn(rank, self.inn, generator=g).to(dev))
        if "zp" in kinds: self.params["z"] = P(self.out)
        if "bias" in kinds: self.params["beta"] = P(self.out)
        self.ystd = 1.0

    def weight(self, W):
        if not self.order: return W
        w = W.float()
        for k in self.order:
            if k == "lut":
                w = w + self.sig * PWL.apply(self.params["u"], self.lut_idx, self.lut_fr)
            elif k == "mono":
                m = self.mono_m; nk = self.params["th"].shape[0] + 1; dx = 2 * m / (nk - 1)
                inc = F.softplus(self.params["th"]) / self.sp0          # exactly 1 at init
                delta = self.sig * self.params["o"] + torch.cat([torch.zeros(1, device=w.device), torch.cumsum(dx * (inc - 1), 0)])
                w = w + PWL.apply(delta, self.mono_idx, self.mono_fr)    # f(v) - v: identity (exactly 0) at init
            elif k == "gs":
                w = (w.view(self.out, self.inn // 128, 128) * self.params["s"].exp()[..., None]).view(self.out, self.inn)
        return w.to(W.dtype)

    def bytes_bits(self):
        """extra storage in bits for this linear (priced as in the brief)"""
        b = 0
        if "lut" in self.kinds: b += 256 * 16
        if "mono" in self.kinds: b += 16 * 16
        if "gs" in self.kinds: b += self.out * (self.inn // 128) * 8
        if "lr" in self.kinds: b += 16 * self.rank * (self.inn + self.out)
        if "zp" in self.kinds: b += 16 * self.out
        if "bias" in self.kinds: b += 16 * self.out
        return b


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MID = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def mxfp4_parts(w):
    """(atoms [out, in] fp32 on the E2M1 grid, scale exponent e [out, in/32] int such that value = atom * 2^e)"""
    o, i = w.shape; x = w.reshape(o, i // 32, 32)
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    e = torch.floor(torch.log2(amax)) - 2; sc = torch.exp2(e)
    a = (x.abs() / sc).clamp(max=6.0)
    grid = torch.tensor(_E2M1, device=w.device); mid = torch.tensor(_E2M1_MID, device=w.device)
    return (torch.sign(x) * grid[torch.bucketize(a, mid)]).reshape(o, i), e[..., 0].long()


def mxfp4_round(w):
    """w [out, in] fp32 -> nearest MXFP4 values: E2M1 atoms x a power-of-two scale per 32 input weights (OCP MX: shared
    exponent floor(log2(amax)) - 2, E2M1 max 6); values beyond 6 x scale clamp"""
    o, i = w.shape; assert i % 32 == 0
    x = w.reshape(o, i // 32, 32)
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    sc = torch.exp2(torch.floor(torch.log2(amax)) - 2)
    a = (x.abs() / sc).clamp(max=6.0)
    grid = torch.tensor(_E2M1, device=w.device); mid = torch.tensor(_E2M1_MID, device=w.device)
    q = grid[torch.bucketize(a, mid)]
    return (torch.sign(x) * q * sc).reshape(o, i)


class Unfrozen:
    """tensor X unfrozen: W = W0 + sig * D, D fp32 (0 at init), W0 the ORIGINAL bf16 weight. mode 'bf16': bf16-rounded
    (fp32 master, bf16 forward = trainable bf16 weights); mode 'mxfp4': straight-through onto the MXFP4 grid (value =
    mxfp4_round(master), gradient = identity)"""
    def __init__(self, W0, mode, dev):
        self.W0 = W0.to(dev).float(); self.sig = float(self.W0.std()); self.mode = mode
        self.D = torch.nn.Parameter(torch.zeros_like(self.W0))

    def master(self): return self.W0 + self.sig * self.D

    def weight(self, dtype):
        w = self.master()
        if self.mode == "mxfp4": w = w + (mxfp4_round(w.detach()) - w).detach()
        return w.to(dtype)


def _fwd2(self, x):
    """heal._lin_fwd + the extra fields (see the module doc)"""
    if heal.MODE["bypass"]: return F.linear(x, self.weight)
    ex = self._ex; wd = self.weight.dtype; t = torch.float32
    if self._hr is not None: x = (x.to(t) * self._hr.exp()).to(wd)
    W = self._uf.weight(wd) if getattr(self, "_uf", None) is not None else self.weight
    y = F.linear(x, ex.weight(W) if ex is not None else W)
    if ex is not None:
        p = ex.params
        if "A" in p: y = y + (F.linear(F.linear(x.to(t), p["B"]), p["A"]) * (ex.sig / math.sqrt(ex.rank))).to(wd)   # fp32: the bf16 N = 16 GEMM faulted the GPU once
        if "z" in p: y = y + (x.to(t).sum(-1, keepdim=True) * (ex.sig * p["z"])).to(wd)
    if self._hc is not None: y = (y.to(t) * self._hc.exp()).to(wd)
    if ex is not None and "beta" in ex.params: y = y + (ex.ystd * ex.params["beta"]).to(wd)
    if getattr(self, "_probe", None) is not None: self._probe.append(float(y.detach().float().pow(2).mean().sqrt()))
    return y


class Student(heal.Student):
    """heal.Student + extra fields (kinds = subset of ARMS) on every trunk linear"""
    def __init__(self, model, wq, kinds=(), **kw):
        super().__init__(model, wq, **kw)
        self.kinds = tuple(kinds); self.X = {}; self.fields = {}
        dev = next(model.parameters()).device
        for key, m in self.lin.items():
            m._key = key; m._ex = None
            if kinds: m._ex = self.fields[key] = Fields(m, kinds, dev)
            m.forward = types.MethodType(_fwd2, m)
            if m._ex is not None:
                for n, p in m._ex.params.items(): self.X[f"{key}:{n}"] = p; self.P[f"{key}:{n}"] = p
        self.nw = sum(m.weight.numel() for m in self.lin.values())

    def unfreeze(self, key, W0, mode):
        """X = key trainable (see Unfrozen); its parameter joins P / X under 'key:D'"""
        m = self.lin[key]; dev = m.weight.device
        m._uf = Unfrozen(W0, mode, dev); self.X[f"{key}:D"] = self.P[f"{key}:D"] = m._uf.D
        return m._uf

    def extra_bpw(self):
        return sum(f.bytes_bits() for f in self.fields.values()) / self.nw

    def n_extra(self): return sum(p.numel() for p in self.X.values())

    @torch.no_grad()
    def calib_out_scale(self, meta, items):
        """sigma_y of every linear (output rms before the bias) on a few windows, for the bias unit"""
        for m in self.lin.values(): m._probe = []
        self.model.eval()
        for it in items:
            ids, pos = meta.window(*it); self.hidden(ids)
        for m in self.lin.values():
            if m._ex is not None: m._ex.ystd = float(np.sqrt(np.mean(np.square(m._probe)))) if m._probe else 1.0
            m._probe = None
        self.model.train()

    def state(self):
        s = super().state()
        s["extra"] = {k: p.detach().cpu().clone() for k, p in self.X.items()}
        return s

    def load_state(self, st):
        super().load_state(st)
        with torch.no_grad():
            for k, v in st.get("extra", {}).items():
                if k in self.X: self.X[k].copy_(v)


def clamp_(stu, trust_scale):
    with torch.no_grad():
        for n, p in stu.P.items():
            f = n.rsplit(":", 1)[1]
            lim = TRUST.get(f, trust_scale)       # r / c / g keep the w06 trust region
            if lim < 1e8: p.clamp_(-lim, lim)


def train(stu, tea, meta, items, hmeta, held, out, a, log=print, extra_state=None):
    """heal.train with per-field trust clamps and lr multipliers (everything else identical: Adam(0.9, 0.99), 16 warm-up
    steps, cosine, accum windows a step, early stop on held, resumable from out/state.pt, best held-out state kept)"""
    groups = {}
    for n, p in stu.P.items(): groups.setdefault(LR_MULT.get(n.rsplit(":", 1)[1], 1.0), []).append(p)
    opt = torch.optim.Adam([{"params": ps, "mult": mu, "lr": a.lr * mu} for mu, ps in groups.items()], lr=a.lr, betas=(0.9, 0.99))
    order = np.concatenate([np.random.default_rng(a.seed + e).permutation(len(items)) for e in range(a.epochs)])
    total = len(order) // a.accum
    if a.max_steps: total = min(total, a.max_steps)
    sp = os.path.join(out, "state.pt")
    st = {"step": 0, "best": None, "best_state": None, "bad": 0, "hist": [], "base_val": None}
    if os.path.exists(sp):
        z = torch.load(sp, weights_only=False); stu.load_state(z["cur"]); opt.load_state_dict(z["opt"]); st = z["st"]
        log(f"resumed at step {st['step']}")
    if st["base_val"] is None:
        st["base_val"] = heal.eval_kl(stu, tea, hmeta, held); st["best"] = st["base_val"]; st["best_state"] = stu.state()
        log(f"step 0 held-out KL {st['base_val']:.6f}")
    stu.model.train(); t0 = time.time(); tl = []
    while st["step"] < total and st["bad"] < a.patience:
        s = st["step"]
        for g in opt.param_groups: g["lr"] = heal.lr_at(s, total, a.lr) * g["mult"]
        opt.zero_grad(set_to_none=True); ls = nr = 0.0
        for j in range(a.accum):
            ids, pos = meta.window(*items[order[s * a.accum + j]])
            loss = heal.window_kl(stu, tea, ids, pos); (loss / 1000.0).backward()
            ls += float(loss.detach()); nr += len(pos)
        opt.step(); clamp_(stu, a.trust)
        st["step"] = s + 1; tl.append(ls / nr)
        if st["step"] % a.eval_every == 0 or st["step"] == total:
            v = heal.eval_kl(stu, tea, hmeta, held)
            if v < st["best"]: st["best"], st["best_state"], st["bad"] = v, stu.state(), 0
            else: st["bad"] += 1
            rec = {"step": st["step"], "train_kl": float(np.mean(tl)), "val_kl": v, "best": st["best"],
                   "s_per_window": (time.time() - t0) / (len(tl) * a.accum)}
            st["hist"].append(rec); tl = []; t0 = time.time()
            with open(os.path.join(out, "train.jsonl"), "a") as fh: fh.write(json.dumps(rec) + "\n")
            log(json.dumps(rec))
            torch.save({"cur": stu.state(), "opt": opt.state_dict(), "st": st}, sp + ".part"); os.replace(sp + ".part", sp)
            if getattr(a, "stop_at", 0) and st["step"] >= a.stop_at: break
    return st


@torch.no_grad()
def score_golden(stu_or_model, gd, out=None, keys=None):
    """evalq.py's scoring of the (student) model on a golden: per-row [kl, top1, gen, 0] f32 (+ gen-masked mean KLD);
    `keys` limits it to the first documents (smoke)"""
    from common import Golden, score_rows, doc_logsoftmax
    model = stu_or_model.model if hasattr(stu_or_model, "model") else stu_or_model
    dec, head = model.get_decoder(), model.get_output_embeddings()
    model.eval(); g = Golden(gd); KL, T1 = [], []
    for i, d in enumerate(g.docs):
        tk, sf = g.doc_tokens(i), d["score_from"]
        for j, lq in doc_logsoftmax(dec, head, tk, sf):
            r0 = d["row0"] + j; n = lq.shape[0]; top = g.top[r0:r0 + n]
            kl, t1 = score_rows(lq, torch.from_numpy(np.ascontiguousarray(top["id"])).cuda(),
                                torch.from_numpy(np.ascontiguousarray(top["lp"])).cuda(),
                                torch.from_numpy(np.asarray(g.rows[r0:r0 + n, 2], np.float64)).cuda())
            KL.append(kl.cpu().numpy()); T1.append(t1.cpu().numpy())
    kl, t1 = np.concatenate(KL), np.concatenate(T1); gen = g.gen[:len(kl)]
    if out:
        with open(out + ".part", "wb") as fh:
            np.stack([kl, t1, gen, np.zeros_like(kl)], 1).astype(np.float32).tofile(fh); fh.flush(); os.fsync(fh.fileno())
        os.replace(out + ".part", out)
    return float(kl[gen].mean()), float(t1[gen].mean())


def load_models(dev="cuda"):
    from common import load_model
    tm, _, _ = load_model(heal.CKPT, dev=dev); sm, _, _ = load_model(heal.CKPT, dev=dev)
    tm.requires_grad_(False); sm.requires_grad_(False)
    return tm, sm


def vram_cap():
    cap = float(os.environ.get("VRAM_CAP_GB", 0))
    if cap: torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))


def pcmp(golden, a, b, boot=2000):
    """paired per-document bootstrap of two score files (pcmp.py's numbers: ratio B/A, diff, se, z, 95 % CI of the ratio)"""
    m = json.load(open(f"{golden}/kld.json"))
    A = np.fromfile(a, np.float32).reshape(-1, 4); B = np.fromfile(b, np.float32).reshape(-1, 4)
    gen = A[:, 2] > 0; sa, sb, n = [], [], []
    for d in m["docs"]:
        k = d["tokens"] - 1 - d["score_from"]; s = slice(d["row0"], d["row0"] + k); gg = gen[s]
        sa.append(A[s, 0][gg].sum()); sb.append(B[s, 0][gg].sum()); n.append(gg.sum())
    sa, sb, n = map(np.asarray, (sa, sb, n))
    rng = np.random.default_rng(0); idx = rng.integers(0, len(n), (boot, len(n)))
    ra = sa[idx].sum(1); rb = sb[idx].sum(1); ratio = rb / ra
    lo, hi = np.percentile(ratio, [2.5, 97.5])
    d = (sb[idx].sum(1) - sa[idx].sum(1)) / n[idx].sum(1)
    return {"kld_A": float(sa.sum() / n.sum()), "kld_B": float(sb.sum() / n.sum()), "ratio": float(sb.sum() / sa.sum()),
            "ratio_ci": [float(lo), float(hi)], "diff": float(sb.sum() / n.sum() - sa.sum() / n.sum()), "se": float(d.std()),
            "docs": len(n), "positions": int(n.sum())}
