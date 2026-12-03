#!/usr/bin/env python3
"""regress53.py --port P --prompts DIR --out FILE.json --tag TAG [--needle 8k,16k | --needle-tokens 131072] [--gen 64]
w253 regression probes on one running radiance server (stdlib only; python3 -I):
  text    a fixed prompt, greedy: the first 300 chars of the reply (compared across builds by the caller: greedy splits only at near-ties)
  image   a generated 256x256 PNG (red square + blue circle on white) as an image_url: reply and whether it names both colours
  needle  a passkey sentence in the middle of the filler (ctx-*.txt repeated to the length asked), then the question: reply, found?, TTFT
Also reads /metrics around each request: draft tokens / accepted (DFlash2 acceptance) and tokens per decode step."""
import argparse, base64, json, os, struct, time, urllib.request, uuid, zlib

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--prompts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--needle", default="")
ap.add_argument("--needle-tokens", type=int, default=0)
ap.add_argument("--gen", type=int, default=64)
a = ap.parse_args()
U = f"http://127.0.0.1:{a.port}"


def metrics():
    out = {}
    for line in urllib.request.urlopen(U + "/metrics", timeout=10).read().decode().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        n = line.split("{")[0].split()[0]
        if n in ("radiance:draft_tokens_total", "radiance:draft_accepted_total", "radiance:engine_steps_decode_total", "radiance:decode_tokens_total") and n not in out:
            out[n] = float(line.rsplit(None, 1)[-1])
    return out


def chat(content, gen):
    body = {"model": "q", "messages": [{"role": "user", "content": content}], "max_tokens": gen, "temperature": 0, "reasoning_effort": "none"}
    req = urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    m0 = metrics(); t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=7200) as r:
        j = json.loads(r.read())
    dt = time.perf_counter() - t0; time.sleep(0.3); m1 = metrics()
    msg = j["choices"][0]["message"]
    txt = (msg.get("content") or "") + ("" if not (msg.get("reasoning_content") or msg.get("reasoning")) else "\n[reasoning] " + (msg.get("reasoning_content") or msg.get("reasoning")))
    d = {k.split(":")[1]: m1.get(k, 0) - m0.get(k, 0) for k in m1}
    return {"reply": txt, "usage": j.get("usage"), "wall_s": dt, "metrics_delta": d,
            "accept_rate": d["draft_accepted_total"] / d["draft_tokens_total"] if d.get("draft_tokens_total") else None,
            "tokens_per_step": d["decode_tokens_total"] / d["engine_steps_decode_total"] if d.get("engine_steps_decode_total") else None}


def png():
    W = H = 256; rows = []
    for y in range(H):
        row = bytearray([0])
        for x in range(W):
            if 30 <= x < 120 and 30 <= y < 120: px = (220, 20, 20)
            elif (x - 180) ** 2 + (y - 180) ** 2 < 55 ** 2: px = (20, 40, 220)
            else: px = (255, 255, 255)
            row += bytes(px)
        rows.append(bytes(row))
    def chunk(t, d): c = struct.pack(">I", len(d)) + t + d; return c + struct.pack(">I", zlib.crc32(t + d))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b"")


def chat_lp(prompt, gen):
    body = {"model": "q", "messages": [{"role": "user", "content": prompt}], "max_tokens": gen, "temperature": 0, "logprobs": True, "top_logprobs": 3}
    req = urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        j = json.loads(r.read())
    ch = j["choices"][0]
    return [(t.get("token"), t.get("logprob"), [(x.get("token"), x.get("logprob")) for x in (t.get("top_logprobs") or [])])
            for t in (ch.get("logprobs") or {}).get("content", [])] , (ch["message"].get("content") or "")


res = {"tag": a.tag}
chat("hello", 4)
DEC = ["Explain how a binary search works and write it in Python.", "Write a short story about a lighthouse keeper who finds a message in a bottle.",
       "What are the main differences between TCP and UDP? Answer in a numbered list.", "Prove that the square root of 2 is irrational."]
res["dec"] = []
for pr in DEC:
    lp, txt = chat_lp(pr, 192)
    res["dec"].append({"prompt": pr, "tokens": lp, "text": txt})
print(a.tag, "dec: %d prompts, %d logprob tokens" % (len(res["dec"]), sum(len(d["tokens"]) for d in res["dec"])), flush=True)
r = chat("List the planets of the solar system in order from the sun, one per line, with one fact each.", 128)
res["text"] = {"reply300": r["reply"][:300], **{k: r[k] for k in ("usage", "accept_rate", "tokens_per_step")}}
print(a.tag, "text:", r["reply"][:100].replace("\n", " "), "| accept", r["accept_rate"], flush=True)
b64 = base64.b64encode(png()).decode()
r = chat([{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
          {"type": "text", "text": "Describe this image: which shapes are there and what colour is each?"}], 96)
low = r["reply"].lower()
res["image"] = {"reply": r["reply"][:400], "names_red": "red" in low, "names_blue": "blue" in low, "usage": r["usage"]}
print(a.tag, "image:", r["reply"][:140].replace("\n", " "), flush=True)
sizes = [("tok", a.needle_tokens)] if a.needle_tokens else []
sizes += [(c, None) for c in a.needle.split(",") if c]
res["needle"] = []
for name, ntok in sizes:
    base = open(os.path.join(a.prompts, "ctx-32k.txt" if ntok else f"ctx-{name}.txt")).read()
    if ntok:
        reps = ntok // 32000 + 1; base = ("\n\n".join([base] * reps))
        base = base[: int(len(base) * ntok / (reps * 32734))]
    key = f"{uuid.uuid4().int % 90000 + 10000}"
    mid = len(base) // 2; cut = base.rfind("\n", 0, mid)
    text = base[:cut] + f"\n\nIMPORTANT NOTE: the secret passkey is {key}. Remember it.\n\n" + base[cut:]
    text = text.rsplit("\n\nSummarize", 1)[0] + "\n\nWhat is the secret passkey mentioned in the text above? Answer with just the number."
    r = chat(text, 24)
    ok = key in r["reply"]
    res["needle"].append({"ctx": name if not ntok else ntok, "prompt_tokens": (r["usage"] or {}).get("prompt_tokens"), "key": key, "found": ok,
                          "reply": r["reply"][:120], "wall_s": r["wall_s"]})
    print(a.tag, "needle", name, (r["usage"] or {}).get("prompt_tokens"), "found" if ok else "MISSED", r["reply"][:60].replace("\n", " "), f"{r['wall_s']:.1f}s", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
