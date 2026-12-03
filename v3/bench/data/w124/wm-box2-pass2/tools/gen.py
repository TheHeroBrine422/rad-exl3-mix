#!/usr/bin/env python3
"""gen.py PORT PROMPTS.jsonl OUT.jsonl C [MAXTOK] -- greedy completions with top-20 logprobs from a running server, C
requests at once (C 1: the decode form at T 1; C 8: T 8 steps), one line per prompt: {"id", "tokens": [...],
"top": [{token: logprob, ...} per step]}. For dcmp.py (frozen vs dev decode numerics). (w124)"""
import json, sys, threading, urllib.request

port, pf, out, C = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
mt = int(sys.argv[5]) if len(sys.argv) > 5 else 128
U = f"http://127.0.0.1:{port}/v1/completions"
P = [json.loads(l) for l in open(pf)]
res = {}


def one(p):
    body = json.dumps({"model": "q", "prompt": p["prompt"], "max_tokens": mt, "temperature": 0, "logprobs": 20,
                       "ignore_eos": True}).encode()
    req = urllib.request.Request(U, data=body, headers={"Content-Type": "application/json"})
    j = json.load(urllib.request.urlopen(req, timeout=1200))
    lp = j["choices"][0].get("logprobs") or {}
    res[p["id"]] = {"id": p["id"], "text": j["choices"][0]["text"], "tokens": lp.get("tokens"), "top": lp.get("top_logprobs")}


for i in range(0, len(P), C):
    th = [threading.Thread(target=one, args=(p,)) for p in P[i:i + C]]
    for t in th: t.start()
    for t in th: t.join()
with open(out, "w") as f:
    for p in P:
        f.write(json.dumps(res.get(p["id"], {"id": p["id"], "error": True})) + "\n")
print(f"{out}: {sum(1 for p in P if p['id'] in res)} of {len(P)} prompts")
