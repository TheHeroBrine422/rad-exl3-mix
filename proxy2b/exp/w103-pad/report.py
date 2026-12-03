#!/usr/bin/env python3
"""report.py O -- #137 (RULES.md): reads O/result.txt ("pair A -> B" lines of pcmp.py) and applies the rule.
report.py --nstat STATS.jsonl -- one line: tr N / tr H (per token) by group kind, median and range (the N sanity line).
Markdown to stdout; a verdict is "interim" until every deciding pair of both seeds is in."""
import json, math, re, statistics, sys

if sys.argv[1] == "--nstat":
    rows = [json.loads(l) for l in open(sys.argv[2])]
    kinds = {"input": r"layers\.\d+\.input$", "attn_out": r"(o_proj|out_proj)\.input$", "post_attn": r"post_attention\.input$",
             "down": r"down_proj\.input$"}
    out = []
    for kd, pat in kinds.items():
        v = [r["trN_trH"] for r in rows if re.search(pat, r["group"]) and not r["group"].endswith("layers.0.input")]
        if v: out.append(f"{kd} med {statistics.median(v):.3g} [{min(v):.3g}, {max(v):.3g}]")
    hs = [r["hsub_vs_calib"] for r in rows]
    print("; ".join(out) + f"; hsub med {statistics.median(hs):.3f} max {max(hs):.3f}")
    sys.exit(0)

O = sys.argv[1]
P = {}
for l in open(f"{O}/result.txt"):
    m = re.search(r"pair (\S+) -> (\S+): (\{.*|\"ratio\".*)$", l)
    if not m: continue
    s = m[3] if m[3].startswith("{") else "{" + m[3]
    s = re.sub(r'"z": (,|$|\})', r'"z": null\1', s)
    if not s.rstrip().endswith("}"): s = s.rstrip() + "}"
    try: P[(m[1], m[2])] = json.loads(s.replace("NaN", "null"))
    except json.JSONDecodeError: continue

SEEDS, KS, RHOS = (0, 1), (3, 2), (10, 25, 50)
sfx = lambda s: "" if s == 0 else f"_s{s}"

def st(a, b, pre=""):
    rs = [(s, P[(pre + a + sfx(s), pre + b + sfx(s))]) for s in SEEDS if (pre + a + sfx(s), pre + b + sfx(s)) in P]
    if not rs: return None
    geo = math.exp(sum(math.log(p["ratio"]) for _, p in rs) / len(rs))
    return dict(rs=rs, n=len(rs), geo=geo, full=len(rs) == len(SEEDS))

def fmt(x):
    if x is None: return "— | — | —"
    per = " ".join(f"s{s} {p['ratio']:.4f} ({p['z']:+.1f})" if p.get("z") is not None else f"s{s} {p['ratio']:.4f}" for s, p in x["rs"])
    return f"{per} | {x['n']} | **{x['geo']:.4f}**"

def tails(x):
    if x is None: return ""
    fl = [f"s{s} KL99 {p['kl99_ratio']:.3f} [{p['kl99_ci'][0]:.3f}, {p['kl99_ci'][1]:.3f}], top1 {p['top1_diff']:+.4f}±{p['top1_se']:.4f}"
          for s, p in x["rs"] if "kl99_ratio" in p]
    flag = any(p.get("kl99_ci", [0])[0] > 1 or p.get("kl999_ci", [0])[0] > 1 for _, p in x["rs"])
    return "; ".join(fl) + (" **TAIL FLAG**" if flag else "")

print("# #137 partial activation denoising (w103): readout\n")
print("Ratios are KL(B) / KL(A), paired per seed (pcmp.py, per-document bootstrap z); geo = geometric mean over seeds.\n")
verdicts, final = {}, True
for k in KS:
    print(f"## K{k}\n")
    print("| slice | A -> B | per seed ratio (z) | n | geo |\n|---|---|---|---|---|")
    for pre, lab in (("", "search2"), ("s3-", "search3")):
        for r in RHOS:
            print(f"| {lab} | r0 -> n{r} | {fmt(st(f'k{k}r0', f'k{k}n{r}', pre))} |")
            print(f"| {lab} | r0 -> d{r} | {fmt(st(f'k{k}r0', f'k{k}d{r}', pre))} |")
            print(f"| {lab} | d{r} -> n{r} | {fmt(st(f'k{k}d{r}', f'k{k}n{r}', pre))} |")
    rep = P.get((f"d1112:k{k}ste_swj", f"s1-k{k}r0"))
    print(f"\nReproduction (search1, d1112 k{k}ste_swj -> today's r0 seed 0; information only): "
          + (f"{rep['ratio']:.4f}" if rep else "—") + "\n")
    cand = {r: st(f"k{k}r0", f"k{k}n{r}") for r in RHOS}
    have = {r: x for r, x in cand.items() if x}
    if not have: verdicts[k] = None; final = False; continue
    rs = min(have, key=lambda r: have[r]["geo"]); R = have[rs]
    D = st(f"k{k}d{rs}", f"k{k}n{rs}")
    C1, C2 = st(f"k{k}r0", f"k{k}n{rs}", "s3-"), st(f"k{k}d{rs}", f"k{k}n{rs}", "s3-")
    full = all(x and x["full"] for x in list(cand.values()) + [D, C1, C2])
    final &= full
    a = R["geo"] <= 0.98; b = D is not None and D["geo"] <= 0.99
    c = C1 is not None and C2 is not None and C1["geo"] < 1 and C2["geo"] < 1
    verdicts[k] = dict(rho=rs / 100, R=R["geo"], D=D and D["geo"], C1=C1 and C1["geo"], C2=C2 and C2["geo"], a=a, b=b, c=c)
    print(f"Best rho (search2): **{rs / 100}**: (a) r0 -> n {R['geo']:.4f} {'≤' if a else '>'} 0.98; "
          f"(b) d -> n {D['geo'] if D else float('nan'):.4f} {'≤' if b else '>'} 0.99; "
          f"(c) search3 r0 -> n {C1['geo'] if C1 else float('nan'):.4f}, d -> n {C2['geo'] if C2 else float('nan'):.4f} "
          f"({'both < 1' if c else 'not both < 1'}){'' if full else ' (interim: pairs missing)'}\n")
    print(f"Tails / top-1 (search2, r0 -> n{rs}): {tails(R)}\n")
print("## Verdict\n")
if any(v is None for v in verdicts.values()): print("no data yet"); sys.exit(0)
ok = all(v["a"] and v["b"] and v["c"] for v in verdicts.values())
dmp = all(v["a"] for v in verdicts.values()) and not ok
word = "PASS" if ok else ("FAIL: the gain is damping (drop)" if dmp else "FAIL (drop)")
print(f"**{word}**{'' if final else ' (interim)'}: " + ", ".join(
    f"K{k} rho* {v['rho']} r0->n {v['R']:.4f} d->n {v['D'] if v['D'] else float('nan'):.4f}" for k, v in verdicts.items()))
