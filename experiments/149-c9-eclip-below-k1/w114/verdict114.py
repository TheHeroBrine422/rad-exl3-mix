#!/usr/bin/env python3
"""verdict114.py A PART -- w114.md: PART 149 | 150 | 151. Scores A/scores/<tag>-<slice>-<part>.json.rows (slice f =
golden-search27f, e = golden-search27e; part x / c) or <tag>-v.json.rows (#151, golden-verify27-w114). Statistics as
#145 (w84/pair84.py pooled, stratified document bootstrap 2000 seed 0; per-document geo / median / better / top share).
Writes A/verdict<PART>.json; prints the tables and, last, "VERDICT<PART> {json}"."""
import json, os, sys
import numpy as np

A, PART = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "117-residual-block-permutation", "w84"))
from pair84 import pair, doc_sums  # noqa: E402

SL = {"f": {p: f"{A}/golden-search27f-{p}" for p in "xc"}, "e": {p: f"/data/w113/b/golden-search27e-{p}" for p in "xc"}}


def rows(tag, s, p): return f"{A}/scores/{tag}-{s}-{p}.json.rows"


def have(tags, s): return all(os.path.exists(rows(t, s, p)) for t in tags for p in "xc")


def perdoc(parts):
    """parts: [(golden, ref_rows, arm_rows)] -> per part and both: geo, median, better, top share"""
    out, allr = {}, []
    for name, (g, a, b) in zip(("x", "c", "v")[:len(parts)] if len(parts) > 1 else ("v",), parts):
        sa = doc_sums(g, a)[0]; sb = doc_sums(g, b)[0]; ok = sa > 0; rr = sb[ok] / sa[ok]; allr.append(rr)
        out[name] = {"docs": int(len(sa)), "geo": float(np.exp(np.log(rr).mean())), "median": float(np.median(rr)),
                     "better": float(np.mean(rr < 1)), "top_share": float((sa / sa.sum()).max())}
    rr = np.concatenate(allr)
    out["both"] = {"docs": int(len(rr)), "geo": float(np.exp(np.log(rr).mean())), "median": float(np.median(rr)), "better": float(np.mean(rr < 1))}
    return out


def cmp2(ref, tag, s):
    G = SL[s]
    pooled = pair([(G[p], rows(ref, s, p), rows(tag, s, p)) for p in "xc"])
    parts = {p: pair([(G[p], rows(ref, s, p), rows(tag, s, p))]) for p in "xc"}
    pd = perdoc([(G[p], rows(ref, s, p), rows(tag, s, p)) for p in "xc"])
    return {"ref": ref, "slice": s, "pooled": pooled, "x": parts["x"], "c": parts["c"], "perdoc": pd}


def line(t, v):
    P = v["pooled"]; d = v["perdoc"]
    return (f"{t:10s} {v['slice']:2s} {P['r']:8.4f} [{P['ci95'][0]:.4f}, {P['ci95'][1]:.4f}] {P['z']:+6.2f} {v['x']['r']:7.4f} {v['c']['r']:7.4f} "
            f"{d['both']['geo']:7.4f} {d['both']['median']:7.4f} {d['both']['better']:6.3f} {d['x']['top_share']:6.3f} {d['c']['top_share']:6.3f}"
            f"  KL ref {P['kld_a']:.5f} arm {P['kld_b']:.5f}")


HDR = f"{'arm':10s} sl {'pooled r':>8s} {'95% CI':>17s} {'z':>6s} {'x r':>7s} {'c r':>7s} {'geo':>7s} {'med':>7s} {'better':>6s} {'top x':>6s} {'top c':>6s}"
res, dec = {}, {}
if PART == "149":
    pairs = [(f"u{k}-e", f"u{k}-c") for k in ("025", "05", "075", "1")] + [("sp-ec", "sp-cc"), ("sp-ee", "sp-cc")]
    print("# #149 C9 e_clip 0.3 (E) vs today (T), arm r = KL(E) / KL(T); one seed (scale-only arms on the same codes)\n" + HDR)
    for s in ("f", "e"):
        for t, ref in pairs:
            if not have((t, ref), s): print(f"{t:10s} {s:2s} not scored"); continue
            res[f"{t}/{s}"] = v = cmp2(ref, t, s); print(line(t, v))

    def cond(k):
        v = res.get(f"u{k}-e/f")
        if v is None: return None
        return bool(v["pooled"]["r"] <= 0.98 and v["x"]["r"] < 1 and v["c"]["r"] < 1 and v["perdoc"]["both"]["geo"] < 1)
    cd = {k: cond(k) for k in ("025", "05", "075")}
    g = res.get("u1-e/f"); guard = None if g is None else bool(g["pooled"]["r"] <= 1.003)
    dec = {"cond": {"K0.25": cd["025"], "K0.5": cd["05"], "K0.75": cd["075"]}, "guard_K1": guard,
           "guard_K1_r": None if g is None else g["pooled"]["r"]}
    if None in cd.values() or guard is None: dec["decision"] = "incomplete"
    elif cd["05"] and guard:
        ks = 0.75 if cd["075"] else 0.5
        lo = 0.125 if cd["025"] else 0.375
        dec["decision"] = f"ADOPT e_clip 0.3 for ladder levels K{lo}..K{ks} (K* = {ks})" + ("" if cd["025"] else "; FLAG: cond fails at K0.25 (K0.125 / 0.25 keep 0.5)")
        dec["K_star"] = ks
    else:
        dec["decision"] = "e_clip stays 0.5 everywhere" + ("" if guard else " (K1 guard fails)") + ("" if cd["05"] else " (cond fails at K0.5)")
    # joint with #145's 27d K0.5 point (sp-ec-ss 0.9593, CI [0.945, 0.972]) on the splice ec arm: inverse-variance of ln r
    v = res.get("sp-ec/f")
    if v:
        se = lambda lo, hi: (np.log(hi) - np.log(lo)) / (2 * 1.96)
        a, sa = np.log(0.9593), se(0.945, 0.972); b, sb = np.log(v["pooled"]["r"]), se(*v["pooled"]["ci95"])
        w = 1 / sa ** 2 + 1 / sb ** 2; j = (a / sa ** 2 + b / sb ** 2) / w
        dec["joint_sp_ec_27d_27f"] = {"r": float(np.exp(j)), "z": float(j / np.sqrt(1 / w))}
elif PART == "150":
    print("# #150 swj fit tokens: arm r = KL(N) / KL(1M) per level (same codes, gate / up scales only)\n" + HDR)
    for k in ("k25", "k4"):
        for n in ("2m", "4m"):
            t, ref = f"{k}-{n}", f"{k}-1m"
            if not have((t, ref), "f"): print(f"{t:10s} f  not scored"); continue
            res[f"{t}/f"] = v = cmp2(ref, t, "f"); print(line(t, v))
    if all(f"k25-{n}/f" in res for n in ("2m", "4m")):
        kl = {"1m": res["k25-2m/f"]["pooled"]["kld_a"], "2m": res["k25-2m/f"]["pooled"]["kld_b"], "4m": res["k25-4m/f"]["pooled"]["kld_b"]}
        best = min(kl, key=kl.get); pick = "1m"
        for n in ("2m", "4m"):
            v = res[f"k25-{n}/f"]
            if v["pooled"]["r"] <= 0.99 and v["x"]["r"] < 1 and v["c"]["r"] < 1 and kl[n] <= 1.003 * kl[best]: pick = n; break
        dec = {"kl_k25": kl, "best": best, "fit_tokens": {"1m": "1,048,576 (stays)", "2m": "2,097,152 (META 2M)", "4m": "4,194,304 (META 4M, windows)"}[pick], "pick": pick}
        if pick != "1m" and f"k4-{pick}/f" in res:
            r4 = res[f"k4-{pick}/f"]["pooled"]["r"]; r25 = res[f"k25-{pick}/f"]["pooled"]["r"]
            dec["k4_r"] = r4; dec["k4_disagrees"] = bool((r4 - 1) * (r25 - 1) < 0 and abs(r4 - 1) >= 0.01)
    else: dec = {"decision": "incomplete"}
elif PART == "151":
    G = f"{A}/golden-verify27-w114"; a, b = f"{A}/scores/v2-300-v.json.rows", f"{A}/scores/k25-1m-v.json.rows"
    if os.path.exists(a) and os.path.exists(b):
        P = pair([(G, a, b)]); d = perdoc([(G, a, b)])
        res["k25-1m_vs_v2-300/v"] = {"pooled": P, "perdoc": d}
        print("# #151 verify row (report only): today's full stack at K2.5 in V2 3.00 vs V2 3.00, golden-verify27-w114")
        print(f"KL V2 3.00 {P['kld_a']:.5f} (top-1 {P['top1_a']:.4f}); K2.5 stack {P['kld_b']:.5f} (top-1 {P['top1_b']:.4f}); "
              f"r {P['r']:.4f} [{P['ci95'][0]:.4f}, {P['ci95'][1]:.4f}] z {P['z']:+.2f}; per-doc geo {d['both']['geo']:.4f} "
              f"median {d['both']['median']:.4f} better {d['both']['better']:.3f} ({d['both']['docs']} docs, top share {d['v']['top_share']:.3f})")
        dec = {"r": P["r"], "ci95": P["ci95"], "geo": d["both"]["geo"]}
    else: dec = {"decision": "incomplete"}
json.dump({"arms": res, "decision": dec}, open(f"{A}/verdict{PART}.json", "w"), indent=1, default=float)
print(f"VERDICT{PART} " + json.dumps(dec, default=float))
