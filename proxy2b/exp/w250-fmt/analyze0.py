#!/usr/bin/env python3
"""analyze0.py DIR -- phase-0 tables: NariQ l_c vs measured swap dKL (Spearman, per type), stability across assignments.
DIR holds nariq-<tag>.json (phase0.py grad), swap-<tag>-<to>.<i>of<n>.jsonl (phase0.py swap), q-<K>.proxy.jsonl (the ladder's
proxy.jsonl per K, for the code-MSE ratio). Writes DIR/phase0.md, phase0.json and scatter png's."""
import glob, json, os, re, sys
import numpy as np
from scipy.stats import spearmanr, kendalltau

D = sys.argv[1]
TYPES = [("mlp_gate", r"mlp\.gate_proj"), ("mlp_up", r"mlp\.up_proj"), ("mlp_down", r"mlp\.down_proj"), ("attn_q", r"self_attn\.q_proj"),
         ("attn_k", r"self_attn\.k_proj"), ("attn_v", r"self_attn\.v_proj"), ("attn_o", r"self_attn\.o_proj"),
         ("gdn_qkv", r"linear_attn\.in_proj_qkv"), ("gdn_z", r"linear_attn\.in_proj_z"), ("gdn_out", r"linear_attn\.out_proj")]
def typ(k): return next(n for n, r in TYPES if re.search(r, k))
def layer(k): return int(k.split("layers.")[1].split(".")[0])
LAD = "2 2.5 2.625 3 3.5 4 4.125 4.5 5 6".split()
CNAME = {"K25": lambda k: "2.5", "K4": lambda k: "4", "mixF": lambda k: "2" if ".mlp." in k else "3"}

def load_swaps(tag, to):
    base = None; v = {}
    for f in sorted(glob.glob(f"{D}/swap-{tag}-{to}.*of*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r["key"] == "BASE": base = r["kld"] if base is None else base
            else: v[r["key"]] = r["kld"]
    return base, v

def nariq(tag):
    j = json.load(open(f"{D}/nariq-{tag}.json"))["tensors"]; out = {}
    for k, t in j.items():
        c = CNAME[tag](k); ips = [(n, x) for n, x in t["ip"].items() if n not in ("bf16", c)]
        out[k] = {"l_c": float(np.mean([0.5 * x for _, x in ips])), "l_bf16": t["ip"]["bf16"], "ips": dict(ips), "mse_c": t["mse_c"],
                  "wnorm2": t["wnorm2"], "n": t["n"], "c": c}
    return out

def sp(x, y):
    if len(x) < 3: return None
    r = spearmanr(x, y); return float(r.statistic), float(r.pvalue)

res = {}; lines = []
tags = [t for t in ("K25", "K4", "mixF") if os.path.exists(f"{D}/nariq-{t}.json")]
for tag in tags:
    nq = nariq(tag); base, sw = load_swaps(tag, "bf16")
    if not sw: continue
    keys = sorted(set(nq) & set(sw)); gain = np.array([base - sw[k] for k in keys]); lc = np.array([nq[k]["l_c"] for k in keys])
    l1 = np.array([nq[k]["l_bf16"] for k in keys])
    r = {"n": len(keys), "base_kld": base, "spearman_lc": sp(lc, gain), "spearman_first_order_bf16": sp(l1, gain),
         "kendall_lc": float(kendalltau(lc, gain).statistic), "sum_swap_gain": float(gain.sum()), "sum_first_order": float(l1.sum()), "sum_lc": float(lc.sum()),
         "per_type": {}}
    for tn, _ in TYPES:
        ii = [i for i, k in enumerate(keys) if typ(k) == tn]
        r["per_type"][tn] = {"n": len(ii), "spearman_lc": sp(lc[ii], gain[ii]), "spearman_fo": sp(l1[ii], gain[ii])}
    # does l_c rank within a type but fail across types?  size-normalised version
    n = np.array([nq[k]["n"] for k in keys]); r["spearman_lc_per_weight"] = sp(lc / n, gain / n)
    res[tag] = r
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        for tn, _ in TYPES:
            ii = [i for i, k in enumerate(keys) if typ(k) == tn]
            ax[0].scatter(np.maximum(lc[ii], 1e-9), np.maximum(gain[ii], 1e-9), s=10, label=tn)
            ax[1].scatter(np.maximum(l1[ii], 1e-9), np.maximum(gain[ii], 1e-9), s=10)
        for a_, xl in zip(ax, ("NariQ l_c (mean over other widths of 1/2 <G, Wc - Wk>)", "first-order <G, Wc - W_bf16>")):
            a_.set_xscale("log"); a_.set_yscale("log"); a_.set_xlabel(xl); a_.set_ylabel("measured dKL (swap tensor to bf16)")
        ax[0].legend(fontsize=6); fig.suptitle(f"{tag}: Spearman l_c {r['spearman_lc'][0]:.3f}, first-order {r['spearman_first_order_bf16'][0]:.3f}")
        fig.tight_layout(); fig.savefig(f"{D}/scatter-{tag}.png", dpi=110); plt.close(fig)
    except Exception as e: print("plot failed", e)

# swap to K + 1 at K2.5 (secondary)
b35, sw35 = load_swaps("K25", "K3.5")
if sw35 and "K25" in tags:
    nq = nariq("K25"); keys = sorted(set(nq) & set(sw35)); g = np.array([b35 - sw35[k] for k in keys]); lc = np.array([nq[k]["l_c"] for k in keys])
    res["K25_to_K3.5"] = {"n": len(keys), "spearman_lc": sp(lc, g), "sum_gain": float(g.sum())}

# stability of l_c across assignments (Spearman between the per-tensor l_c of two assignments; top-quartile overlap)
stab = {}
for i, a in enumerate(tags):
    for b in tags[i + 1:]:
        na, nb = nariq(a), nariq(b); ks = sorted(set(na) & set(nb)); x = np.array([na[k]["l_c"] for k in ks]); y = np.array([nb[k]["l_c"] for k in ks])
        q = len(ks) // 4; top = lambda v: set(np.argsort(-v)[:q])
        stab[f"{a}~{b}"] = {"spearman": sp(x, y), "top25_overlap": len(top(x) & top(y)) / q,
                            "per_type_spearman": {tn: sp(x[[j for j, k in enumerate(ks) if typ(k) == tn]], y[[j for j, k in enumerate(ks) if typ(k) == tn]]) for tn, _ in TYPES}}
        # swap-gain stability (measured) where both exist
        sa, sb = load_swaps(a, "bf16"), load_swaps(b, "bf16")
        if sa[1] and sb[1]:
            kk = sorted(set(sa[1]) & set(sb[1])); stab[f"{a}~{b}"]["swap_spearman"] = sp(np.array([sa[0] - sa[1][k] for k in kk]), np.array([sb[0] - sb[1][k] for k in kk]))
res["stability"] = stab
json.dump(res, open(f"{D}/phase0.json", "w"), indent=1)

f = lambda v: "-" if v is None else f"{v[0]:+.3f}"
lines.append("| assignment | tensors | base KLD | Spearman l_c vs swap gain | first-order <G,Wc-W> vs swap gain | l_c per weight | sum swap gain | sum first-order | sum l_c |\n|---|---|---|---|---|---|---|---|---|")
for t in tags:
    if t in res:
        r = res[t]; lines.append(f"| {t} | {r['n']} | {r['base_kld']:.5f} | {f(r['spearman_lc'])} (p {r['spearman_lc'][1]:.1e}) | {f(r['spearman_first_order_bf16'])} | {f(r['spearman_lc_per_weight'])} | {r['sum_swap_gain']:.5f} | {r['sum_first_order']:.5f} | {r['sum_lc']:.5f} |")
lines.append("\nPer type (Spearman l_c / first-order vs swap gain):\n\n| type | " + " | ".join(t for t in tags if t in res) + " |\n|---|" + "---|" * len([t for t in tags if t in res]))
for tn, _ in TYPES:
    lines.append(f"| {tn} | " + " | ".join(f"{f(res[t]['per_type'][tn]['spearman_lc'])} / {f(res[t]['per_type'][tn]['spearman_fo'])} (n={res[t]['per_type'][tn]['n']})" for t in tags if t in res) + " |")
lines.append("\nStability of l_c across assignments:\n\n| pair | Spearman l_c | top-25 % overlap | Spearman of the measured swap gains |\n|---|---|---|---|")
for k, v in stab.items(): lines.append(f"| {k} | {f(v['spearman'])} | {v['top25_overlap']:.2f} | {f(v.get('swap_spearman'))} |")
open(f"{D}/phase0.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
