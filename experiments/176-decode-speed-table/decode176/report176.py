#!/usr/bin/env python3
"""report176.py RES [ROWS.txt] -- #176 (w138) tables from run176.sh's results.

Per row and context, over the measured runs (warmups dropped): median server ms per decode step (engine seconds inside
decode-only steps / their count), median client ms per token (first -> last streamed chunk / (tokens - 1)) and tok/s,
median TTFT (client: send -> first chunk), tokens per decode step (> 1 with speculation), spread (max - min of the
server step over the 5 runs). Per row: container bytes, the server's VRAM budget (static weights, KV, encoder towers,
the token embedding's placement), rocm-smi before / after (temperature, power cap) and the sampler during the row
(median power, sclk, mclk). Writes RES/summary.json and prints markdown."""
import glob, json, os, re, statistics, sys

res = sys.argv[1]
order = []
if len(sys.argv) > 2:
    order = [l.split()[0] for l in open(sys.argv[2]) if l.strip() and not l.startswith("#")]
med = statistics.median


def smi_card(j):
    return next(iter(j.values())) if j else {}


def num(s):
    m = re.search(r"([\d.]+)", str(s))
    return float(m.group(1)) if m else None


def serve_info(path):
    out = {}
    if not os.path.exists(path):
        return out
    for l in open(path, errors="replace"):
        for key, pat in (("static_weights", r"^\s+static weights\s+([\d.]+ \w+)"), ("vram_kv", r"^\s+vram_kv\s+([\d.]+ \w+)"),
                         ("vram_weights", r"^\s+vram_weights\s+([\d.]+ \w+)"), ("towers", r"encoder towers \(([\d.]+ \w+) a rank\) (\w+)"),
                         ("embd", r"placement: token embedding \(([\d.]+ \w+) a rank\) (\w+)"), ("load", r"I load: one pass .* in ([\d.]+ s)")):
            m = re.search(pat, l)
            if m and key not in out:
                out[key] = " ".join(m.groups())
    return out


rows = {}
for f in sorted(glob.glob(f"{res}/*.jsonl")):
    b = os.path.basename(f)[:-6]
    if b.startswith(("smi-", "prof-")):
        continue
    recs = [json.loads(l) for l in open(f)]
    if not recs:
        continue
    r = {"tag": b, "build": recs[0]["build"], "pack": recs[0]["pack"], "pack_bytes": recs[0]["pack_bytes"],
         "spec": recs[0]["spec"], "card_hip": recs[0]["card_hip"], "card_bus": recs[0].get("card_bus"), "ctx": {}}
    for c in ("0", "4k", "16k", "32k"):
        m = [x for x in recs if x["ctx"] == c and not x["warmup"]]
        if not m:
            continue
        st = [x["srv_ms_per_decode_step"] for x in m]
        r["ctx"][c] = {"n": len(m), "prompt_tokens": med([x["prompt_tokens"] for x in m]),
                       "srv_ms_step": med(st), "srv_ms_step_spread": max(st) - min(st),
                       "srv_tok_per_step": med([x["srv_tokens_per_decode_step"] for x in m]),
                       "srv_ms_per_token": med([x["srv_ms_per_token_in_steps"] for x in m]),
                       "client_ms_tok": med([x["client_ms_per_token"] for x in m]),
                       "client_tok_s": med([x["client_tok_s"] for x in m]),
                       "ttft_ms": med([x["client_ttft_ms"] for x in m]),
                       "srv_log_tok_s": med([x["srv_log"]["tok_s"] for x in m if x.get("srv_log")]) if any(x.get("srv_log") for x in m) else None,
                       "gauge_best_ms": m[-1].get("gauge_step_best_ms"), "gauge_recent_ms": m[-1].get("gauge_step_recent_ms"),
                       "accept": (sum(x["srv_draft_accepted"] for x in m) / max(1, sum(x["srv_draft_tokens"] for x in m)))
                       if any(x["srv_draft_tokens"] for x in m) else None,
                       "text_head": m[0]["text_head"][:80]}
    pre = json.loads(open(f"{res}/smi-{b}-pre.json").read(), strict=False) if os.path.exists(f"{res}/smi-{b}-pre.json") else {}
    post = json.loads(open(f"{res}/smi-{b}-post.json").read(), strict=False) if os.path.exists(f"{res}/smi-{b}-post.json") else {}
    loaded = json.load(open(f"{res}/smi-{b}-loaded.json")) if os.path.exists(f"{res}/smi-{b}-loaded.json") else {}
    samp = [json.loads(l)["smi"] for l in open(f"{res}/smi-{b}.jsonl")] if os.path.exists(f"{res}/smi-{b}.jsonl") else []
    sc = [smi_card(s) for s in samp]
    busy = [s for s in sc if num(s.get("GPU use (%)", 0)) and num(s.get("GPU use (%)")) > 50]
    pc, qc, lc = smi_card(pre.get("pre")), smi_card(post.get("post")), smi_card(loaded.get("loaded"))
    r["smi"] = {"pre_temp_junction": num(pc.get("Temperature (Sensor junction) (C)")), "pre_power_cap_W": num(pc.get("Max Graphics Package Power (W)")),
                "post_temp_junction": num(qc.get("Temperature (Sensor junction) (C)")), "post_temp_mem": num(qc.get("Temperature (Sensor memory) (C)")),
                "post_power_cap_W": num(qc.get("Max Graphics Package Power (W)")),
                "pre_pids": pre.get("pids"), "pre_vram_used_MiB": round(num(pc.get("VRAM Total Used Memory (B)")) / 2**20) if pc.get("VRAM Total Used Memory (B)") else None, "post_pids": post.get("pids"),
                "vram_used_loaded_GiB": round(num(lc.get("VRAM Total Used Memory (B)")) / 2**30, 2) if lc.get("VRAM Total Used Memory (B)") else None,
                "load_s": loaded.get("load_s"),
                "busy_samples": len(busy),
                "busy_power_W_med": med([num(s["Average Graphics Package Power (W)"]) for s in busy]) if busy else None,
                "busy_sclk_MHz_med": med([num(s["sclk clock speed:"]) for s in busy]) if busy else None,
                "busy_mclk_MHz_med": med([num(s["mclk clock speed:"]) for s in busy]) if busy else None,
                "busy_temp_junction_max": max(num(s["Temperature (Sensor junction) (C)"]) for s in busy) if busy else None}
    r["serve"] = serve_info(f"{res}/serve-{b}.log")
    rows[b] = r

json.dump(rows, open(f"{res}/summary.json", "w"), indent=1)
keys = [k for k in order if k in rows] + [k for k in rows if k not in order]
print("| row | build | spec | GB | ctx 0 srv / client ms | 4k | 16k | 32k | tok/s ctx 0 | TTFT 0 / 4k / 16k / 32k ms | tok/step | spread ms |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for k in keys:
    r = rows[k]
    c = r["ctx"]
    cell = lambda x: f"{c[x]['srv_ms_step']:.2f} / {c[x]['client_ms_tok']:.2f}" if x in c else "-"
    tt = " / ".join(f"{c[x]['ttft_ms']:.0f}" if x in c else "-" for x in ("0", "4k", "16k", "32k"))
    tps = " / ".join(f"{c[x]['srv_tok_per_step']:.2f}" for x in ("0", "4k", "16k", "32k") if x in c)
    spr = max((c[x]["srv_ms_step_spread"] for x in c), default=0)
    print(f"| {k} | {r['build']} | {r['spec']} | {r['pack_bytes'] / 1e9:.2f} | {cell('0')} | {cell('4k')} | {cell('16k')} | {cell('32k')} | "
          f"{c['0']['client_tok_s']:.1f} | {tt} | {tps} | {spr:.2f} |" if "0" in c else f"| {k} | incomplete |")
print()
print("| row | static weights | towers | embedding | VRAM used loaded GiB | power cap W | busy power W | sclk MHz | mclk MHz | Tj pre / max / post °C | card VRAM used before start MiB |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for k in keys:
    r, s = rows[k], rows[k]["smi"]
    sv = r["serve"]
    print(f"| {k} | {sv.get('static_weights')} | {sv.get('towers')} | {sv.get('embd')} | {s['vram_used_loaded_GiB']} | {s['pre_power_cap_W']} / {s['post_power_cap_W']} | "
          f"{s['busy_power_W_med']} | {s['busy_sclk_MHz_med']} | {s['busy_mclk_MHz_med']} | {s['pre_temp_junction']} / {s['busy_temp_junction_max']} / {s['post_temp_junction']} | "
          f"{s['pre_vram_used_MiB']} |")
