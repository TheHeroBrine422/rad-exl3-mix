#!/usr/bin/env python3
"""mkwin114.py GOLDEN CALIB.jsonl POOLS.json BASE_META OUT TOKENS SEED [WIN] -- #150's 4M META (../w114.md): BASE_META's
documents (start 0, or their "start") + WIN-token windows [WIN w, WIN (w + 1)) of qad-pool documents not in BASE_META,
drawn per category (uniform within a category, fixed SEED) up to TOKENS x the category's share of the qad pool's
uncapped tokens minus what BASE_META already holds of that category. Tokens-only META in mkmeta.py's layout (kld.json
docs[] {source, tokens, score_from 0, orig, start} + tokens.i32; GOLDEN's header kept). Also OUT.ledger.json: one entry
per document (score_from = first window start, tokens = last window end) for eval/pools/ledger_add.py.
Refuses to overwrite a META of other documents."""
import collections, hashlib, json, os, random, sys, time
import numpy as np

g, calib, pools, base, out, T, seed = sys.argv[1:8]; T = int(T); seed = int(seed)
WIN = int(sys.argv[8]) if len(sys.argv) > 8 else 4096
m = json.load(open(f"{g}/kld.json")); toks = np.memmap(f"{g}/tokens.i32", np.int32, "r")
toff = np.concatenate([[0], np.cumsum([d["tokens"] for d in m["docs"]])])
cal = [json.loads(l) for l in open(calib)]; pool = json.load(open(pools))["pool"]
assert len(cal) == len(pool) == len(m["docs"])
cat = [d["category"] for d in cal]
bm = json.load(open(f"{base}/kld.json"))
have = {(d["orig"], d.get("start", 0)) for d in bm["docs"]}
for d in bm["docs"]: assert d.get("start", 0) % WIN == 0 and d["tokens"] <= WIN, d
qad = [i for i, p in enumerate(pool) if p == "qad"]
tot = collections.Counter(); hv = collections.Counter()
for i in qad: tot[cat[i]] += int(m["docs"][i]["tokens"])
for d in bm["docs"]: hv[cat[d["orig"]]] += d["tokens"]
allt = sum(tot.values())
cand = collections.defaultdict(list)
for i in qad:
    n = int(m["docs"][i]["tokens"])
    for s in range(0, n, WIN):
        if (i, s) not in have: cand[cat[i]].append((i, s, min(WIN, n - s)))
rng = random.Random(seed); add = []; got = collections.Counter()
for c in sorted(tot):
    want = T * tot[c] / allt - hv[c]
    xs = cand[c][:]; rng.shuffle(xs)
    for i, s, n in xs:
        if got[c] >= want: break
        add.append((i, s, n)); got[c] += n
docs, parts = [], []
for d in bm["docs"]:
    i, s = d["orig"], d.get("start", 0)
    docs.append({"source": d["source"], "tokens": d["tokens"], "score_from": 0, "orig": i, "start": s})
    parts.append(np.asarray(toks[toff[i] + s:toff[i] + s + d["tokens"]]))
for i, s, n in sorted(add):
    docs.append({"source": m["docs"][i]["source"], "tokens": int(n), "score_from": 0, "orig": i, "start": s})
    parts.append(np.asarray(toks[toff[i] + s:toff[i] + s + n]))
hd = {k: v for k, v in m.items() if k not in ("docs", "rows", "top")}
hd.update({"format": "tokens-only", "golden": os.path.abspath(g), "tokens": int(sum(len(p) for p in parts)), "base": os.path.abspath(base),
           "windows": WIN, "seed": seed, "asked": T, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "docs": docs})
if os.path.exists(f"{out}/kld.json"):
    if json.load(open(f"{out}/kld.json"))["docs"] != docs: sys.exit(f"{out} holds another META")
    print(f"{out}: same documents, nothing to do"); sys.exit(0)
os.makedirs(out, exist_ok=True)
np.concatenate(parts).astype(np.int32).tofile(f"{out}/tokens.i32.part"); os.replace(f"{out}/tokens.i32.part", f"{out}/tokens.i32")
kj = json.dumps(hd).encode()
open(f"{out}/kld.json.part", "wb").write(kj); os.replace(f"{out}/kld.json.part", f"{out}/kld.json")
span = {}
for d in docs:
    a, b = d["start"], d["start"] + d["tokens"]; o = span.get(d["orig"]); span[d["orig"]] = (min(a, o[0]), max(b, o[1])) if o else (a, b)
lj = {k: v for k, v in hd.items() if k != "docs"}
lj["docs"] = [{"orig": i, "score_from": a, "tokens": b, "source": m["docs"][i]["source"]} for i, (a, b) in sorted(span.items())]
json.dump(lj, open(f"{out}.ledger.json", "w"))
byc = collections.Counter()
for d in docs: byc[cat[d["orig"]]] += d["tokens"]
print(f"META {len(docs)} windows ({len(span)} documents, +{len(add)} windows), {hd['tokens']} tokens -> {out} "
      f"(kld.json sha256 {hashlib.sha256(kj).hexdigest()[:16]}): " + ", ".join(f"{c} {byc[c]}" for c in sorted(byc)))
