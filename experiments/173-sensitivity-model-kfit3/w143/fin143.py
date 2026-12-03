# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""fin143.py -- #173-02 (w143, RULES-173-02.md): M1 refitted with the A8 rows and the sub-1 fix candidates, on top of
w133's fin133.py (imported, not edited). Differences from fin133: every row keeps its act mode (ds rows' "mode", obs
files' "mode", --obs-a8 files are all mode a8), and the model variants
  F1  M1 + ext mode                       (candidates173 M1, ext {"prof", "lam2", "mode"})
  F2  F1 + kfit3's saturation sat
  F3  F1 with lam2's quadratic linearised outside the fit rows' log P range (ext "lamlin")

  python3 fin143.py fit   OUT.json MENU CANDS F --ds DS --obs .. [--obs-a8 ..] [--hold TAGS.json --fold i]
  python3 fin143.py cv    OUT.json MENU CANDS F --ds DS --obs .. [--obs-a8 ..] --fits FIT0.json,..  (held-out wMSE)
  python3 fin143.py curve OUT.json MENU CANDS F FIT.json --ds .. --obs ..    (uniform levels, head u4, base embedding)
  python3 fin143.py solve OUT.json MENU CANDS F FIT.json --ds .. --obs .. --sizes .. [fin133 solve options]
  python3 fin143.py resid OUT.json MENU CANDS F FIT.json --ds .. --obs .. --tags TAGS.json   (row residuals)
F is F1 / F2 / F3 (or any candidates173 model name: then no mode term, as fin133)."""
import json, math, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "w133")); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools", "search", "v3"))
import fin133 as F133         # noqa: E402
import ev133 as E             # noqa: E402
import m133 as MM             # noqa: E402
import fit as FT              # noqa: E402

MN = MM.MN
VARIANTS = {"F1": {"ext": {"mode": True}}, "F2": {"ext": {"mode": True}, "sat": True}, "F3": {"ext": {"mode": True, "lamlin": True}}}


class LModel(MM.XModel):
    """XModel + "lamlin": the lam2 curvature term is quadratic inside [lo, hi] = the fit rows' log P range at x and
    continued linearly (value and slope) outside, so the part transform does not turn over when extrapolating"""

    def fit(self, idx=None, xi=None):
        self.fit_idx = None if idx is None else np.asarray(idx, int)
        return super().fit(idx, xi)

    def _range(self, x):
        k = tuple(np.asarray(x).round(12).tolist())
        if getattr(self, "_rk", None) != k:
            self._mats(); idx = getattr(self, "fit_idx", None)
            if idx is None: idx = np.arange(len(self.D.rows))
            MO = np.asarray(self.modes, object) if self.modes is not None else None
            lp = np.log(self.core(x, self.EV[idx], self.FI[idx], self.LVI[idx], MO))
            self._rk, self._rv = k, (float(lp.min()), float(lp.max()))
        return self._rv

    def gpart(self, x, logP, isx):
        if not self.ext.get("lamlin"): return super().gpart(x, logP, isx)
        L = self.layout(); z = np.array(logP, float)
        base = np.where(isx, self.lam(x) * z, z) if self.xscale else z
        if "lam1" not in L: return base
        lo, hi = self._range(x); m = self.m0
        k = np.where(isx, x[L["lam1"]][0], x[L["mu1"]][0])
        zc = np.clip(z, lo, hi)
        q = 0.5 * k * (zc - m) ** 2 + k * (zc - m) * (z - zc)            # quadratic inside, tangent line outside
        return base + q


def variant(cands, name):
    if name in VARIANTS:
        c = json.loads(json.dumps(cands["models"]["M1"])); v = VARIANTS[name]
        c["ext"] = dict(c.get("ext") or {}, **v["ext"]); c["sat"] = bool(v.get("sat")); return c
    return cands["models"][name]


def build(menu, obs, c):
    opts = c.get("opts", {"tau": 0.02, "beta": "0", "xscale": True})
    D = FT.SData(menu, obs)
    return LModel(D, ext=c.get("ext"), modes=[o.get("mode", "f16") for o in obs], tau=opts.get("tau", 0.02),
                  phi_sd=opts.get("phi_sd", 1.0), beta=str(opts.get("beta", "0")), theta_sd=opts.get("theta_sd", 4.0),
                  v3_group_sd=opts.get("v3_group_sd", 0.3), smooth=opts.get("smooth", 0.5), xscale=bool(opts.get("xscale", False)),
                  sat=bool(c.get("sat")))


def rows(ds, menu, extra, extra_a8, relabel):
    """fin133.rows + the act mode of every row"""
    obs = F133.rows(ds, menu, list(extra) + list(extra_a8), 10 ** 9, relabel)
    mode = {}
    for o in ds.d["obs"] + ds.d["prior"]: mode[o["tag"]] = o.get("mode", "f16")
    for p in extra:
        for l in open(p):
            o = json.loads(l); mode[o["tag"]] = o.get("mode", "f16")
    for p in extra_a8:
        for l in open(p):
            mode[json.loads(l)["tag"]] = "a8"
    for o in obs: o["mode"] = mode.get(o["tag"], "f16")
    return obs


def offsets(Mo, x, idx):
    """profiled label offsets from rows idx (as XModel.predict_rows with prof): {label index: offset}"""
    g = Mo.gpart(x, np.log(Mo.core(x, Mo.EV[idx], Mo.FI[idx], Mo.LVI[idx], np.asarray(Mo.modes, object)[idx])), Mo.XM[idx])
    km = np.log([Mo.D.rows[i]["kld"] for i in idx]); se = np.array([Mo.D.rows[i]["se"] for i in idx])
    w = 1.0 / (se * se + Mo.tau ** 2); sl = Mo.SLI[idx]
    num = np.bincount(sl, w * (km - g), minlength=Mo.NS); den = np.bincount(sl, w, minlength=Mo.NS)
    return num / np.maximum(den, 1e-300)


def main(argv=None):
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("out"); ap.add_argument("menu"); ap.add_argument("rest", nargs="*")
    ap.add_argument("--ds"); ap.add_argument("--obs", nargs="*", default=[]); ap.add_argument("--obs-a8", nargs="*", default=[])
    ap.add_argument("--hold"); ap.add_argument("--fold", type=int); ap.add_argument("--nfold", type=int, default=5)
    ap.add_argument("--fits"); ap.add_argument("--tags")
    a, extra = ap.parse_known_args(argv)
    M = MN.Menu.load(a.menu); cands = json.load(open(a.rest[0])); name = a.rest[1]; c = variant(cands, name)
    ds = E.DS(a.ds); obs = rows(ds, M, a.obs, a.obs_a8, c.get("relabel"))
    Mo = build(M, obs, c); Mo.layout()
    if a.cmd == "fit":
        idx = list(range(len(obs))); held = []
        if a.hold is not None:
            H = sorted(json.load(open(a.hold))); held = [t for j, t in enumerate(H) if j % a.nfold == a.fold]
            idx = [i for i, o in enumerate(obs) if o["tag"] not in held]
        x = Mo.fit(idx); pr = Mo.predict_rows(x, idx); km = np.array([obs[i]["kld"] for i in idx])
        L = Mo.layout()
        rep = {"variant": name, "rows": len(idx), "held": held, "params": int(Mo.N), "cost": float(Mo.res.cost),
               "rmse_log": float(np.sqrt(np.mean(np.log(pr / km) ** 2))), "lam": Mo.lam(x),
               "mode": {m: {"a": float(x[L["mo"]][2 * j]), "c": float(abs(x[L["mo"]][2 * j + 1]) * 1e-3)} for j, m in enumerate(Mo.mlist)} if "mo" in L else None,
               "sat": float(Mo.unpack(x)["sat"]) if Mo.unpack(x)["sat"] else None,
               "lam1": float(x[L["lam1"]][0]) if "lam1" in L else None, "mu1": float(x[L["mu1"]][0]) if "mu1" in L else None}
        json.dump({"model": name, "menu": a.menu, "obs_tags": [o["tag"] for o in obs], "fit_idx": idx, "report": rep, "x": x.tolist()}, open(a.out, "w"))
        print(json.dumps(rep)); return 0
    if a.cmd == "cv":                                                   # held-out weighted MSE of the folds' rows
        res = []
        for fp in a.fits.split(","):
            F = json.load(open(fp)); x = np.array(F["x"]); held = F["report"]["held"]
            hidx = [i for i, o in enumerate(obs) if o["tag"] in held]; tidx = F["fit_idx"]
            Mo.fit_idx = np.asarray(tidx, int); Mo._rk = None
            off = offsets(Mo, x, tidx)
            g = Mo.gpart(x, np.log(Mo.core(x, Mo.EV[hidx], Mo.FI[hidx], Mo.LVI[hidx], np.asarray(Mo.modes, object)[hidx])), Mo.XM[hidx])
            for i, gi in zip(hidx, g):
                o = obs[i]; d = gi + off[Mo.SLI[i]] - math.log(o["kld"])
                res.append({"tag": o["tag"], "err_log": float(d), "se": o["se"], "w": 1.0 / (o["se"] ** 2 + 0.02 ** 2)})
        w = np.array([r["w"] for r in res]); e = np.array([r["err_log"] for r in res])
        out = {"variant": name, "n": len(res), "wmse": float(np.sum(w * e * e) / np.sum(w)), "rmse": float(np.sqrt(np.mean(e * e))), "rows": res}
        json.dump(out, open(a.out, "w"), indent=1); print(f"{name}: CV n {out['n']} wMSE {out['wmse']:.5f} rmse {out['rmse']:.4f}"); return 0
    F = json.load(open(a.rest[2])); x = np.array(F["x"]); assert len(x) == Mo.N, (len(x), Mo.N)
    if a.cmd == "resid":
        tags = set(json.load(open(a.tags))); idx = [i for i, o in enumerate(obs) if o["tag"] in tags]
        pr = Mo.predict_rows(x, list(range(len(obs))))
        out = {obs[i]["tag"]: {"pred": float(pr[i]), "meas": obs[i]["kld"], "err_log": float(math.log(pr[i] / obs[i]["kld"])), "se": obs[i]["se"]} for i in idx}
        json.dump(out, open(a.out, "w"), indent=1)
        for t, v in sorted(out.items()): print(f"{t:44s} meas {v['meas']:.5f} pred {v['pred']:.5f} log err {v['err_log']:+.3f} (se {v['se']:.3f})")
        return 0
    # curve / solve: fin133's code with this model
    def _build(menu, obs_, c_):                                         # fin133 adds the bytes offset to ITS menu object
        Mo.D.M = menu; return Mo
    F133.build = _build
    F133.rows = lambda *k, **kw: obs
    if F.get("fit_idx") is not None and len(F["fit_idx"]) < len(obs): Mo.fit_idx = np.asarray(F["fit_idx"], int)
    return F133.main([a.cmd, a.out, a.menu, a.rest[0], "M1", a.rest[2], "--ds", a.ds] + extra)


if __name__ == "__main__":
    sys.exit(main())
