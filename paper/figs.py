#!/usr/bin/env python3
"""figs.py -- figures for exl3-v2v3.tex from the repo's data files (run from /workspace/rad-local/paper/)."""
import json, collections, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = ".."
plt.rcParams.update({"font.size": 8, "figure.dpi": 200, "axes.grid": True, "grid.alpha": 0.3, "legend.fontsize": 7})
W1 = 3.4   # one column, inches

def save(f, name):
    f.tight_layout(); f.savefig(f"fig/pdf/{name}.pdf"); f.savefig(f"fig/png/{name}.png", dpi=600); plt.close(f)

# 1. board frontier
d = json.load(open(f"{R}/tools/search/lb/results-2026-11-04.json")); P = d["params"]
ser = collections.defaultdict(list)
for e in d["entries"]:
    n, g = e["name"], e.get("group", "")
    b, k = e["bytes"] * 8 / P, e["scores"].get("kld_mean")
    if k is None: continue
    lab = {"exl3v2": "EXL3-V2 (ours)", "iqr4": "IQR-V4", "iqr3": "IQR-V3", "ud": "unsloth UD (GGUF)"}.get(g)
    if g == "exl3" and n.startswith("EXL3-SC"): lab = "EXL3 reference (SC)"
    if lab: ser[lab].append((b, k, e.get("gemm_us")))
f, ax = plt.subplots(figsize=(W1, 2.6))
sty = {"EXL3-V2 (ours)": ("C0", "o", "-"), "IQR-V4": ("C3", "s", "-"), "IQR-V3": ("C1", "s", ":"),
       "EXL3 reference (SC)": ("C2", "^", "--"), "unsloth UD (GGUF)": ("0.5", "x", "")}
for lab, pts in ser.items():
    pts.sort(); x, y = [p[0] for p in pts], [p[1] for p in pts]
    c, m, ls = sty[lab]; ax.plot(x, y, ls or "none", color=c, marker=m, ms=3, lw=1, label=lab)
fp = [e for e in d["entries"] if e["name"] == "Qwen3.8-27B-FP8"][0]
ax.plot(fp["bytes"] * 8 / P, fp["scores"]["kld_mean"], "k*", ms=6, label="official FP8")
ax.set_yscale("log"); ax.set_xlim(1.3, 9.2); ax.set_xlabel("bits per weight"); ax.set_ylabel("mean KL (private corpus)")
ax.legend(loc="upper right"); save(f, "board")

# 2. speed vs size
f, ax = plt.subplots(figsize=(W1, 2.0))
for lab in ("EXL3-V2 (ours)", "IQR-V4", "IQR-V3"):
    pts = sorted(p for p in ser[lab] if p[2]); c, m, _ = sty[lab]
    ax.plot([p[0] for p in pts], [p[2] / 1000 for p in pts], "-", color=c, marker=m, ms=3, lw=1, label=lab)
ax.axhline(fp["gemm_us"] / 1000, color="k", ls="--", lw=0.8, label="official FP8")
ax.axhspan(4.0, 4.3, color="C0", alpha=0.15, label="EXL3-V3 fast: target (est.)")
ax.set_xlabel("bits per weight"); ax.set_ylabel("GEMM ms / layer"); ax.set_ylim(0, 9)
ax.legend(loc="center", bbox_to_anchor=(0.5, 0.66), ncol=2, fontsize=6); save(f, "speed")

# 3. fractional / sub-1 error curve (CPU proxy)
rows = [json.loads(l) for l in open(f"{R}/data/e3-sweeps/fracsweep.jsonl")]
by = collections.defaultdict(dict)
for r in rows: by[(r["layer"], r["w"])][r["bits"]] = r["rel"]
f, ax = plt.subplots(figsize=(W1, 2.3))
ks = sorted({k for v in by.values() for k in v})
med = [np.median([v[k] for v in by.values() if k in v]) for k in ks]
for v in by.values():
    kk = sorted(v); ax.plot(kk, [v[k] for k in kk], "-", color="0.75", lw=0.6)
ax.plot(ks, med, "o-", color="C0", ms=3, lw=1.2, label="median of 14 tensors")
kk = np.array([k for k in ks if k >= 1]); ax.plot(kk, med[ks.index(1)] * 4.0 ** (-(kk - 1)), "k--", lw=0.8,
                                                 label=r"$D(R)\propto 2^{-2K}$ from K1")
ax.set_yscale("log"); ax.set_xlabel("K (bits per weight)"); ax.set_ylabel("relative proxy error")
ax.legend(); save(f, "frac")

# 4. the 0.8B stack (KL ratio vs the tuned base, means over seeds)
f, ax = plt.subplots(figsize=(W1, 2.2))
steps = ["base", "+ H_out\n(Σdy², diag)", "+ swj", "+ writers\n(asym ρ0)", "+ healing"]
# measured cumulative ratios vs base, mean of seeds 0 / 1 (data/d1104/stack-vs-base.txt)
k3 = [1.0, 0.907, 0.880, 0.755, 0.671]
k2 = [1.0, 0.932, 0.850, 0.704, 0.503]
x = np.arange(len(steps)); w = 0.38
ax.bar(x - w / 2, k3, w, label="K3", color="C0"); ax.bar(x + w / 2, k2, w, label="K2", color="C1")
for i, (a, b) in enumerate(zip(k3, k2)):
    ax.text(i - w / 2, a + 0.01, f"{a:.2f}", ha="center", fontsize=6); ax.text(i + w / 2, b + 0.01, f"{b:.2f}", ha="center", fontsize=6)
ax.set_xticks(x); ax.set_xticklabels(steps, fontsize=6.5); ax.set_ylabel("KL ratio vs tuned base"); ax.set_ylim(0, 1.12)
ax.legend(loc="upper right"); save(f, "stack")

# 5. heavy tail: per-block energy of the gate diagonal by layer
E = json.load(open(f"{R}/data/hconv/block-energy-gate.json"))
L = sorted(int(k) for k in E["rows"]); M = np.array([E["rows"][str(l)] for l in L]); M = M / np.median(M, 1, keepdims=True)
f, ax = plt.subplots(figsize=(W1, 2.3))
im = ax.imshow(np.log10(M).T, aspect="auto", cmap="magma", origin="lower", extent=(-0.5, L[-1] + 0.5, -0.5, M.shape[1] - 0.5))
cb = f.colorbar(im, ax=ax); cb.set_label("log10 energy / median block")
ax.set_xlabel("layer (ffn gate_proj)"); ax.set_ylabel("128-sequence block (0-based)"); ax.grid(False); save(f, "tail")

# 6. hconv: plain vs block-normalized
f, ax = plt.subplots(figsize=(W1, 2.0))
txt = open(f"{R}/data/hconv/result-2026-11-04.txt").read()
last = txt[txt.rindex("reference: plain mean"):txt.rindex("reference: block-normalized")]
arms = dict(re.findall(r"^\s*((?:dy|bn)\d+)\s+19\s+([0-9.]+)", last, re.M))
def tr(n): b = n // 128; return 64 * ((b + 1) // 2 + (b + 1) % 2) if False else 128 * ((b + 1) // 2)
for pre, lab, c in (("dy", "plain mean", "C3"), ("bn", "block-normalized", "C0")):
    xs = sorted(int(k[2:]) for k in arms if k.startswith(pre) and int(k[2:]) // 128 % 2 == 1)
    seqs = [128 * ((n // 128 + 1) // 2) for n in xs]
    ax.plot(seqs, [float(arms[f"{pre}{n}"]) for n in xs], "o-", color=c, ms=3, lw=1, label=lab)
ax.set_xlabel("training sequences (27B Σdy² diagonal)"); ax.set_ylabel("E_out vs no H_out (K2.5)")
ax.legend(); save(f, "hconv")

# 7. healing curves (held-out KL, normalised to step 0)
cur, C = None, collections.defaultdict(list)
for l in open(f"{R}/data/heal-curves/curves.txt"):
    if l.startswith("#"): cur = l[1:].strip().split("/")[-1]; continue
    r = json.loads(l); C[cur].append((r["step"], r["val_kl"]))
base = {"k3": 0.087072, "k2": 0.420164}
f, ax = plt.subplots(figsize=(W1, 2.2))
names = {"h-k3edyswjasym_r0": ("K3, 2 epochs × 1,024 qad", "C0", "--"), "h-k3edyswjasym_r0_sp": ("K3, 1 pass × 2,048 qad", "C0", "-"),
         "h-k2edyswjasym_r0": ("K2, 2 epochs", "C1", "--"), "h-k2edyswjasym_r0_sp": ("K2, 1 pass qad", "C1", "-")}
for k, pts in C.items():
    if k not in names: continue
    b = base["k3" if "k3" in k else "k2"]; lab, c, ls = names[k]
    ax.plot([0] + [p[0] for p in pts], [1] + [p[1] / b for p in pts], ls, color=c, lw=1, label=lab)
ax.axvline(256, color="0.6", lw=0.6); ax.text(258, 0.94, "epoch 2", fontsize=6, color="0.4")
ax.set_xlabel("step (4 windows of 2,048 tokens)"); ax.set_ylabel("held-out KL / unhealed"); ax.legend(fontsize=6)
save(f, "heal")

# 8. A1 per layer
A = {}
for fn in ("a1-cpu1.jsonl", "a1-cpu2.jsonl"):
    for l in open(f"{R}/data/a1/{fn}"):
        r = json.loads(l); A[(r["layer"], r["K"], r["arm"])] = r["rel_D"]
f, ax = plt.subplots(figsize=(W1, 1.9))
for arm, c in (("ug", "C0"), ("u", "C2")):
    ls = [l for l in range(64) if (l, 2.5, arm) in A]
    ax.plot(ls, [A[(l, 2.5, arm)] / A[(l, 2.5, "D")] for l in ls], "-", color=c, lw=1,
            label={"ug": "predict from up+gate", "u": "predict from up only"}[arm])
ls = [l for l in range(64) if (l, 2.5, "ugperm") in A]
ax.plot(ls, [A[(l, 2.5, "ugperm")] / A[(l, 2.5, "D")] for l in ls], "k.", ms=3, label="control: permuted predictors")
ax.set_xlabel("layer"); ax.set_ylabel("down_proj error vs plain (K2.5)"); ax.legend(fontsize=6); save(f, "a1")

# 9. 27B paired swap tests (K2.5 unless marked): KL ratio per pair, approx. 95% interval from the paired z
# (SE of log ratio ~ |log r| / |z|); z None = not reported in the LOG (open marker, no interval). Sources:
# docs/experiments/LOG.md 2026-11-05 10:40 / 9:30 PM CST, 2026-11-06 04:50 / 05:40 / 10:20 CST, 6:10 / 7:20 / 7:50 /
# 8:55 / 10:25 PM CST, 2026-11-07 1:50 AM CST (#33-28, #101, #104, #77); seed-pair z from swap27's result.txt.
P27 = [  # label, ratio, z, group
    ("seed: base \u2192 s1", 0.975, -2.5, "floor"),
    ("seed: base \u2192 s2", 0.9852, -1.26, "floor"),
    ("seed: s1 \u2192 s2", 1.0102, 1.08, "floor"),
    ("seed, K4: base \u2192 s1", 1.0062, 0.42, "floor"),
    ("H_out bn, seed 0", 0.972, -2.2, "hout"),
    ("H_out bn, seed 1", 0.9923, -0.7, "hout"),
    ("H_out bn, seed 2", 0.9762, -2.2, "hout"),
    ("H_out plain, seed 0", 0.983, -1.6, "hout"),
    ("H_out bn, K4, seed 0", 0.961, -2.5, "hout"),
    ("xcorp H_in, seed 0", 0.988, -1.2, "hin"),
    ("xcorp H_in, seed 1", 0.9971, -0.24, "hin"),
    ("swj, seed 0", 0.9346, -12.5, "swj"),
    ("swj, seed 1", 0.9346, -14.6, "swj"),
    ("swj on H_out bn, seed 0", 0.9244, -14.4, "swj"),
    ("swj on H_out bn, seed 1", 0.9210, -13.9, "swj"),
    ("swj, K4, head-matched (verify)", 0.9903, None, "swj"),
    ("swj, K4 on H_out, head-matched (verify)", 0.9870, None, "swj"),
    ("tile CD (attn_qg), seed 1", 0.9994, None, "cd"),
    ("tile CD (attn_qg), seed 0", 0.9997, None, "cd"),
]
col = {"floor": "0.4", "hout": "C3", "hin": "C2", "swj": "C0", "cd": "C4"}
f, ax = plt.subplots(figsize=(W1, 3.5))
for i, (lab, r, z, g) in enumerate(P27[::-1]):
    if z is None:
        ax.plot(r, i, "o", mfc="white", mec=col[g], ms=3.5); continue
    se = abs(np.log(r) / z); lo, hi = r * np.exp(-1.96 * se), r * np.exp(1.96 * se)
    ax.plot([lo, hi], [i, i], "-", color=col[g], lw=1.2); ax.plot(r, i, "o", color=col[g], ms=3.5)
ax.axvline(1, color="k", lw=0.8); ax.axvspan(0.982, 1.018, color="0.85", zorder=0)
ax.set_yticks(range(len(P27))); ax.set_yticklabels([p[0] for p in P27[::-1]], fontsize=6)
ax.set_xlabel("KL ratio vs paired control"); ax.set_xlim(0.89, 1.035); ax.grid(axis="y", alpha=0)
save(f, "pairs27")
print("figures written")
