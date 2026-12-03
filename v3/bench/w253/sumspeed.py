#!/usr/bin/env python3
"""sumspeed.py [MACHINE dad1|box2] -- pull finished speed rows (res/*.done: jsonl, smi.csv, vram.txt, serve.log head) into data/w253/res/ and print markdown tables:
prefill tok/s by context, decode (batch 1) tok/s + ms/step + tokens/step + draft acceptance, batch 4 / 8 aggregate, per (file, DFlash2) row, ours vs oot (median of the timed runs;
min-max in brackets), mean card power / sclk during the row. Rows with a -r2 suffix are the reversed-order repeat; reported as extra repeats of the same cell."""
import csv, glob, json, os, re, statistics as st, subprocess, sys

def hosts_env():
    """KEY=VALUE lines of the machine-local hosts file (not in git); environment variables win."""
    d = {}
    try:
        for l in open(os.environ.get("RAD_HOSTS_ENV", "/workspace/rad-local/hosts.env")):
            if "=" in l and not l.lstrip().startswith("#"): k, v = l.split("=", 1); d[k.strip()] = v.strip().strip("'\"")
    except OSError: pass
    d.update({k: v for k, v in os.environ.items() if k in d or k.startswith(("BOX2_", "ICEMAN_", "LOCAL_LLM", "SSH_KEY", "DBOX_"))})
    return d

M = sys.argv[1] if len(sys.argv) > 1 else "dad1"
D = f"/workspace/rad-exl3-mix/data/w253/res-{M}"; os.makedirs(D, exist_ok=True)
SSH = {"dad1": ["/workspace/rad-local/bin/ssh-dad1.sh"],
       "box2": ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=20", "-i", hosts_env()["SSH_KEY"], "-p", hosts_env()["BOX2_PORT"], "root@" + hosts_env()["BOX2_HOST"]]}[M]
def run(c): return subprocess.run(SSH + [c], capture_output=True).stdout
pre = "sp-" if M == "dad1" else "sp2-"
for t in run(f"cd /data/w253/res && ls {pre}*.done 2>/dev/null").decode().split():
    tag = t[:-5]
    for ext in (".jsonl", ".smi.csv", ".vram.txt", ".yaml"):
        p = f"{D}/{tag}{ext}"
        if not os.path.exists(p): open(p, "wb").write(run(f"cat /data/w253/res/{tag}{ext}"))
    p = f"{D}/{tag}.serve.head"
    if not os.path.exists(p): open(p, "wb").write(run(f"grep -h 'static weights\\|kv cache  \\|activation arena\\|weights by tier\\|^I VRAM budget\\|card total\\|already held\\|claimable' /data/w253/res/{tag}.serve.log | head -12"))
def med(v): return st.median(v) if v else None
def fmt(v, n=1):
    if not v: return "–"
    return f"{st.median(v):.{n}f} [{min(v):.{n}f}–{max(v):.{n}f}]" if len(v) > 1 else f"{v[0]:.{n}f}"
cells = {}   # (file, df, build) -> dict of metric -> list
smi = {}
for jl in sorted(glob.glob(f"{D}/{pre}*.jsonl")):
    tag = os.path.basename(jl)[:-6]
    m = re.match(rf"{pre}(ours-rb|ours|oot-nc|oot-wpe|oot-wvo|oot-both|oot-pfwu|oot-pfw|oot-pfu|oot-pf5|oot-fix2|oot-fix|oot)-(.+)-df(on|off)-([AB])(-r2|-s)?$", tag)
    if not m: continue
    b, f, df, t, r2 = m.groups()
    c = cells.setdefault((f, df, b), {})
    for l in open(jl):
        r = json.loads(l)
        if r.get("warmup"): continue
        if r["kind"] == "prefill" and r.get("prefill_tok_s"): c.setdefault(f"pf {r['ctx']}", []).append(r["prefill_tok_s"])
        if r["kind"] == "decode":
            c.setdefault(f"dec {r['ctx']} tok/s", []).append(r.get("client_tok_s") or 0)
            if r.get("srv_ms_per_decode_step"): c.setdefault(f"dec {r['ctx']} ms/step", []).append(r["srv_ms_per_decode_step"])
            if r.get("srv_tokens_per_decode_step"): c.setdefault(f"dec {r['ctx']} tok/step", []).append(r["srv_tokens_per_decode_step"])
            if r.get("srv_draft_tokens"): c.setdefault(f"dec {r['ctx']} accept", []).append(r["srv_draft_accepted"] / r["srv_draft_tokens"])
        if r["kind"] == "batch":
            c.setdefault(f"b{r['batch']} agg tok/s", []).append(r["agg_tok_s"])
            if r.get("srv_ms_per_decode_step"): c.setdefault(f"b{r['batch']} ms/step", []).append(r["srv_ms_per_decode_step"])
            if r.get("srv_tokens_per_decode_step"): c.setdefault(f"b{r['batch']} tok/step", []).append(r["srv_tokens_per_decode_step"])
    sp = f"{D}/{tag}.smi.csv"
    if os.path.exists(sp):
        rows = list(csv.reader(open(sp)))
        if len(rows) > 2:
            h = rows[0]; pi = [i for i, x in enumerate(h) if "Power" in x]; si = [i for i, x in enumerate(h) if x.startswith("sclk clock speed")]
            pw, sc = [], []
            for x in rows[1:]:
                try:
                    pw.append(float(x[pi[0]])); sc.append(float(re.search(r"\((\d+)", x[si[0]]).group(1)))
                except Exception: pass
            c.setdefault("power W (mean of 2 s samples)", []).append(st.mean(pw) if pw else 0); c.setdefault("sclk MHz (mean)", []).append(st.mean(sc) if sc else 0)
BUILDS = ["ours", "oot", "oot-fix", "oot-fix2", "ours-rb", "oot-nc", "oot-wpe", "oot-pf5", "oot-wvo", "oot-both", "oot-pfw", "oot-pfu", "oot-pfwu"]
keys = [k for k in dict.fromkeys(k for c in cells.values() for k in c)]
files = sorted(set(f for f, _, _ in cells))
print(f"## {M}\n")
rr = lambda x, y: ('%.3f' % (med(x) / med(y))) if x and y and med(y) else '–'
for f in files:
    for df in ("on", "off"):
        bs = [b for b in BUILDS if (f, df, b) in cells]
        if "ours" not in bs or "oot" not in bs: continue
        extra = [b for b in bs if b not in ("ours", "oot")]
        print(f"### {f}, DFlash2 {df}\n")
        print("| metric | " + " | ".join(bs) + " | oot / ours |" + "".join(f" {b} / ours |" for b in extra))
        print("|---|" + "---|" * (len(bs) + 1 + len(extra)))
        for k in keys:
            vals = {b: cells[(f, df, b)].get(k) for b in bs}
            if not vals["ours"] and not vals["oot"]: continue
            n = 3 if "accept" in k else (2 if "step" in k else 1)
            print(f"| {k} | " + " | ".join(fmt(vals[b], n) for b in bs) + f" | {rr(vals['oot'], vals['ours'])} |" + "".join(f" {rr(vals[b], vals['ours'])} |" for b in extra))
        print()
