#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""select252.py (colo) -- w252: build the three report-only read sets from the candidate pools of src252.py, deduplicated against everything we have (dd252 index) and against each other.
  python3 -I select252.py CANDDIR INDEX.npz OUTDIR SLOTS.json [--seed 252] [--gap-rows 430000]
Order: JN-ood, JN-gap, JN-calib (calib last: it needs the most documents). A document is used once over all three sets.
  JN-calib: 350 slots = a stratified subset of JV31's 422 documents (category, kind, token length). Each slot is filled with a NEW document of the same category and kind whose length is within ~[0.7, 1.4] x the slot's
            (text from the long-document sources is cut to the slot's length at paragraph breaks; chats / traces are cut at a turn end), diversifying over sources. Chats are rendered as the challenge / xcorp do (default template, xhigh preamble).
  JN-gap:   JX31's cell mix by SCORED rows (long-docs 30 / multilingual-text 20 / agent-sessions 15 / multilingual-chat 12 / code-langs 10 / long-chat 8 / tools-other 5), whole documents <= 65,536 tokens, sources round-robin; chats rendered as xgap does.
  JN-ood:   quotas per category (lowres 50 / math-latex 50 / legal-patent 50 / structured 50 / rare-code 50 / literary 50 / verylong 8).
Dedup (dd252): external = sampled 13-gram windows of the document found in the index (calib + public + xcorp-v1 + xgap-v1 new, boilerplate windows excluded); internal = the same against the documents already accepted into any set.
Rejected when >= 10 % of a text document's windows (or >= 40 windows) are external / internal; chats: >= 30 % of the windows that end in model-written (scored) tokens (tool schemas / system text of the prompt are shared across data sets and not counted).
Outputs per set S in OUT/S/: docs/xg-fin.c<k>.jsonl (+ .meta.jsonl), xg-fin.jsonl (+ meta), xg-fin.chunks.json, xg-fin.stats.json (the names chain232.py expects), OUT/S.manifest.jsonl (no text: ids, sources, licences, hashes, overlap numbers)."""
import argparse, collections, glob, hashlib, json, os, random, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dd252 as D
import genmask181 as G

ap = argparse.ArgumentParser(); ap.add_argument("cand"); ap.add_argument("index"); ap.add_argument("out"); ap.add_argument("slots")
ap.add_argument("--seed", type=int, default=252); ap.add_argument("--gap-rows", type=int, default=430000); ap.add_argument("--chunk-tokens", type=int, default=2_000_000)
ap.add_argument("--ext-text", type=float, default=0.10); ap.add_argument("--only", default="ood,gap,calib")
a = ap.parse_args()
from transformers import AutoTokenizer
TK = AutoTokenizer.from_pretrained("/data/models/qwen38-27b-bf16"); TK.model_max_length = 10 ** 9
S_, E_, A_, NL_ = G.ids(TK)
IX = D.Index(a.index)
RNG = random.Random(a.seed)
DEEP = 100_000
USED = set()                       # candidate uids already in a set
ACC = collections.Counter()        # sampled windows of accepted documents -> number of accepted documents holding them (internal dedup)
REJ = collections.Counter()


def ids_of(text): return np.asarray(TK(text, add_special_tokens=False)["input_ids"], np.int64)


# ------------------------------------------------------------------ candidates
CANDS = []
for f in sorted(glob.glob(f"{a.cand}/*.jsonl")):
    for i, l in enumerate(open(f)):
        c = json.loads(l); c["uid"] = f"{c['sid']}#{i}"; c["lang"] = c.get("lang"); CANDS.append(c)
print(f"{len(CANDS)} candidates from {len(set(c['sid'] for c in CANDS))} sources", flush=True)
BYSID = collections.defaultdict(list)
for c in CANDS: BYSID[c["sid"]].append(c)
CALIB_CODE_OK = lambda sid: sid.startswith("commit_file_") and sid[len("commit_file_"):] in ("python", "javascript", "java", "c", "c++", "c#", "go", "rust", "php", "ruby", "typescript", "kotlin", "swift", "scala", "shell", "sql", "lua", "r", "perl", "haskell") or sid in ("vault", "html", "ghcode")
# sources reserved for ood (a doc of these never goes to calib / gap): the low-resource scripts and structured / rare-code families are not in the challenge mix
OOD_ONLY = lambda sid: sid.startswith("commit_diff_")


LONG_SIDS = ("pre1929", "loc", "usgpo", "regulations")


def cat_of(c, setname, want=None):
    u = c["set_use"].get(setname)
    if setname == "calib" and want == "long" and c["sid"] in LONG_SIDS: return "long"          # the JV31 'long' category: one 100k-token document (a window of a long public-domain book / government document)
    if u is None: return None
    if setname == "calib" and u == "code" and not CALIB_CODE_OK(c["sid"]): return None
    if setname == "gap" and OOD_ONLY(c["sid"]): return None
    return u


def prompt_for(c, setname):
    return c["extra"]["prompt_calib"] if setname == "calib" and c["kind"] == "chat" and "prompt_calib" in c["extra"] else c["prompt"]


# ------------------------------------------------------------------ cutting
def cut_text(text, target, rng, n_total=None):
    """a paragraph-aligned window of ~target tokens (<= 1.06 x)"""
    n_total = n_total or len(ids_of(text)); cpt = len(text) / max(n_total, 1)
    for attempt in range(8):
        tc = int(target * cpt * (0.97 if attempt == 0 else 0.97 ** (attempt + 1)))
        if tc >= len(text): piece = text
        else:
            lo = rng.randrange(0, len(text) - tc); s = text.find("\n\n", lo); s = lo if s < 0 or s > lo + 20000 else s + 2
            e = text.rfind("\n\n", s + tc // 2, s + tc); piece = text[s:(e if e > 0 else s + tc)].strip("\n")
        n = len(ids_of(piece))
        if n <= target * 1.06 and n >= target * 0.8 or tc >= len(text): return piece, n
        cpt *= target / max(n, 1)
    return None, 0


def cut_chat(prompt, target):
    """the longest prefix of a rendered chat that ends at an assistant <|im_end|> and has <= target tokens"""
    ends = [m.end() for m in re.finditer(r"<\|im_end\|>\n(?=<\|im_start\|>user)", prompt)]       # an assistant turn closed, a user turn follows
    if not ends: return None, 0
    n_all = len(ids_of(prompt)); cpt = len(prompt) / n_all
    best = None
    for e in ends:
        if e / cpt > target * 1.15: break
        best = e
    if best is None: return None, 0
    piece = prompt[:best].rstrip("\n"); n = len(ids_of(piece))
    while n > target and len(ends) > 1:
        ends = [x for x in ends if x < best]
        if not ends: return None, 0
        best = ends[-1]; piece = prompt[:best].rstrip("\n"); n = len(ids_of(piece))
    return (piece, n) if n <= target * 1.06 else (None, 0)


# ------------------------------------------------------------------ dedup + gen rows
def evaluate(ids, kind):
    """-> (ok, info). Text: every window counts. Chat: only windows ending in model-written tokens (genmask181's rule) count, against the index and against the accepted docs"""
    if kind == "chat":
        gen = G.doc_gen(ids, S_, E_, A_, NL_)
        n, h = IX.scan(ids, gen)
        s, e = D.sampled_pos(ids); s = s[gen[e] == 1].tolist()
    else:
        n, h = IX.scan(ids); s = D.sampled(ids).tolist()
    hi = sum(1 for x in s if 0 < ACC.get(x, 0) < 3)
    fe, fi = h / max(n, 1), hi / max(len(s), 1)
    lim = 0.3 if kind == "chat" else a.ext_text
    ok = not (fe >= lim or fi >= lim or (kind != "chat" and (h >= 40 or hi >= 40)))
    return ok, {"windows": n, "ext_hits": h, "ext_frac": round(fe, 4), "int_hits": hi, "int_frac": round(fi, 4)}


def accept_windows(ids):
    for x in set(D.sampled(ids).tolist()): ACC[x] += 1


def doc_rows(ids):
    w = G.doc_gen(ids, S_, E_, A_, NL_); return int(w[1:].sum())


def mkdoc(c, setname, cat, prompt, ids, info, **extra):
    h = hashlib.sha256(prompt.encode()).hexdigest()
    return {"uid": c["uid"], "sid": c["sid"], "set": setname, "cell": cat, "category": cat, "source": c["source"], "kind": c["kind"], "tokens": len(ids), "gen_rows": doc_rows(ids), "lang": c.get("lang"),
            "lic": c.get("lic"), "file": c.get("file"), "sha256": h, "dd": info, "prompt": prompt, **extra}


def try_accept(c, setname, cat, prompt, **extra):
    ids = ids_of(prompt)
    if len(ids) < 32 or len(ids) > 262144: REJ["length"] += 1; return None
    ok, info = evaluate(ids, c["kind"])
    if not ok: REJ["dup-" + c["sid"].split("_")[0]] += 1; return None
    d = mkdoc(c, setname, cat, prompt, ids, info, **extra)
    if d["gen_rows"] < 16: REJ["few-gen-rows"] += 1; return None
    accept_windows(ids); USED.add(c["uid"]); return d


# ------------------------------------------------------------------ set builders
class RR:
    """round-robin over groups of candidates (seeded shuffles)"""
    def __init__(self, cands, key, seed):
        rng = random.Random(seed); self.g = collections.defaultdict(list)
        for c in cands: self.g[key(c)].append(c)
        for v in self.g.values(): rng.shuffle(v)
        self.keys = sorted(self.g); rng.shuffle(self.keys); self.k = 0

    def empty(self): return not any(self.g[k] for k in self.keys)

    def next(self):
        for _ in range(len(self.keys)):
            k = self.keys[self.k % len(self.keys)]; self.k += 1
            if self.g[k]: return self.g[k].pop()
        return None


def gap_ranges(cell):
    return {"long-docs": (8192, 65536), "multilingual-text": (150, 8000), "agent-sessions": (2500, 65536), "multilingual-chat": (60, 30000), "code-langs": (700, 8000),
            "long-chat": (3000, 40000), "tools-other": (250, 8000)}[cell]


def build_gap():
    SHARE = {"long-docs": 30, "multilingual-text": 20, "agent-sessions": 15, "multilingual-chat": 12, "code-langs": 10, "long-chat": 8, "tools-other": 5}
    docs = []
    for cell, sh in SHARE.items():
        target = a.gap_rows * sh / 100; lo, hi = gap_ranges(cell)
        pool = [c for c in CANDS if c["uid"] not in USED and cat_of(c, "gap") == cell]
        if cell == "long-docs": pool = [c for c in pool if c["tokens"] >= (lo if not c["sid"].startswith(("pre1929", "loc", "wikisource", "bhl")) else 20000)]      # books / wikisource: whole long docs or windows
        else: pool = [c for c in pool if lo <= c["tokens"] <= hi and not (cell == "code-langs" and c["tokens"] >= 8192)]
        if cell == "long-docs": pool = [c for c in pool if c["tokens"] <= 70000 or c.get("extra", {}).get("book") or c["sid"] in ("pre1929", "loc", "bhl") or c["sid"].startswith("wikisource")]
        rr = RR(pool, lambda c: c["sid"], a.seed * 7 + sum(map(ord, cell))); rows = 0; got = []; skips = 0
        while rows < target and not rr.empty():
            c = rr.next()
            if c is None: break
            prompt = c["prompt"]
            if cell == "long-docs" and c["tokens"] > 65536:                    # whole books: a paragraph-aligned window, log-uniform 8k-64k
                tgt = int(np.exp(RNG.uniform(np.log(8192), np.log(64000)))); prompt, n = cut_text(prompt, tgt, RNG, c["tokens"])
                if not prompt: REJ["window"] += 1; continue
            ids_n = None
            d = None
            # row budget check before the dedup work: the doc's rows from its length (text) or the mask (chat)
            ids = ids_of(prompt); r = doc_rows(ids)
            if rows + r > target * 1.05 and rows > 0:
                skips += 1
                if skips >= 25: break
                continue
            d = try_accept(c, "gap", cell, prompt)
            if d: rows += d["gen_rows"]; got.append(d); skips = 0
        print(f"gap {cell}: target {target:.0f} rows, got {rows} in {len(got)} docs (pool left {sum(len(v) for v in rr.g.values())})", flush=True)
        docs += got
    return docs


def build_ood():
    Q = {"lowres": 50, "math-latex": 50, "legal-patent": 50, "structured": 50, "rare-code": 50, "literary": 50, "verylong": 5}
    rng_rng = random.Random(a.seed + 1); docs = []

    def verse(text):
        ls = [l.strip() for l in text.split("\n") if l.strip()]
        if not (len(ls) >= 14 and np.median([len(l) for l in ls]) <= 48 and np.mean([len(l) <= 70 for l in ls]) >= 0.85): return False
        if np.mean([l[0].isdigit() for l in ls]) >= 0.1: return False                      # contents lists, numbered clauses
        cased = [l for l in ls if l[0].isalpha() and (l[0].isupper() or l[0].islower())]
        return len(cased) < 0.3 * len(ls) or np.mean([l[0].isupper() for l in cased]) >= 0.7      # verse lines start capitalised (caseless scripts: no test)
    def script(text):
        return len(re.findall(r"^(?:[A-Z][A-Z .'’-]{2,28}|\w[\w .'’-]{1,24})[.:]\s", text, re.M)) >= 12 and len(re.findall(r"\b(?:ACT|Act|SCENE|Scene|Enter|Exit|Exeunt)\b", text)) >= 4
    plans = {
        "lowres": (lambda c: c["sid"].startswith("hplt_") and "ood" in c["set_use"] and c["set_use"]["ood"] == "lowres" and 120 <= c["tokens"] <= 6000, lambda c: c["sid"], 50),
        "math-latex": (lambda c: c["set_use"].get("ood") == "math-latex" and 200 <= c["tokens"] <= 9000 and (c["sid"] != "owm" or "$" in c["prompt"] or "\\" in c["prompt"]), lambda c: c["sid"], 50),
        "legal-patent": (lambda c: c["set_use"].get("ood") == "legal-patent" and 500 <= c["tokens"] <= 20000, lambda c: c["sid"], 50),
        "structured": (lambda c: c["set_use"].get("ood") == "structured" and 250 <= c["tokens"] <= 12000 and (c["sid"] != "html" or c["tokens"] >= 400) and (c["sid"] != "ubuntu_irc" or c["tokens"] >= 600), lambda c: c["sid"] if not c["sid"].startswith("commit_diff") else "diff", 50),
        "rare-code": (lambda c: c["sid"].startswith("commit_file_") and c["set_use"].get("ood") == "rare-code" and 300 <= c["tokens"] <= 12000, lambda c: c["sid"], 50),
        "literary": (lambda c: c["set_use"].get("ood") == "literary" and 400 <= c["tokens"] <= 9000 and (verse(c["prompt"]) or script(c["prompt"])), lambda c: c["sid"], 50),
    }
    for cat, (pred, key, n) in plans.items():
        pool = [c for c in CANDS if c["uid"] not in USED and pred(c)]
        rr = RR(pool, key, a.seed * 3 + sum(map(ord, cat))); got = []; fails = 0
        quota = {"structured": None}.get(cat)
        per_src = collections.Counter()
        while len(got) < n and not rr.empty():
            c = rr.next()
            if c is None: break
            if per_src[key(c)] >= (8 if cat == "literary" else 14): continue                      # no source / language dominates a category
            d = try_accept(c, "ood", cat, c["prompt"], verse=bool(cat == "literary" and verse(c["prompt"])), script=bool(cat == "literary" and script(c["prompt"])))
            if d: got.append(d); per_src[key(c)] += 1
        print(f"ood {cat}: {len(got)}/{n} docs ({collections.Counter(d['sid'].split('_')[0] if d['sid'].startswith('hplt') else d['sid'] for d in got).most_common(6)}); pool {len(pool)}", flush=True)
        docs += got
    # very long: whole documents 128k-245k tokens (books, government documents, long agent sessions)
    pool = [c for c in CANDS if c["uid"] not in USED and c["set_use"].get("ood") == "verylong" and 128000 <= c["tokens"] <= 245000]
    pool += [c for c in CANDS if c["uid"] not in USED and c["sid"] in ("usgpo", "regulations", "nebius_swe", "ccbench", "nemo_agentic_inter") and 128000 <= c["tokens"] <= 245000]
    rr = RR(pool, lambda c: c["sid"], a.seed + 99); got = []
    while len(got) < Q["verylong"] and not rr.empty():
        c = rr.next()
        if c is None: break
        d = try_accept(c, "ood", "verylong", c["prompt"])
        if d: got.append(d)
    print(f"ood verylong: {len(got)}/{Q['verylong']} docs tokens {[d['tokens'] for d in got]} pool {len(pool)}", flush=True)
    return docs + got


def build_calib(n_slots=350):
    slots = json.load(open(a.slots))
    byc = collections.defaultdict(list)
    for s in slots: byc[s["category"]].append(s)
    rng = random.Random(a.seed + 5); chosen = []; tot = len(slots)
    quota = {c: round(len(v) * n_slots / tot) for c, v in byc.items()}
    while sum(quota.values()) > n_slots: quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < n_slots: quota[max(quota, key=lambda c: len(byc[c]) * n_slots / tot - quota[c])] += 1
    for c, v in byc.items(): rng.shuffle(v); chosen += v[:quota[c]]
    chosen.sort(key=lambda s: -s["tokens"])
    print(f"calib slots {len(chosen)} {dict(quota)}", flush=True)
    srccount = collections.defaultdict(collections.Counter); docs = []; short = collections.Counter()
    for sl in chosen:
        cat, L, kind = sl["category"], sl["tokens"], sl["kind"]
        pool = [c for c in CANDS if c["uid"] not in USED and c["kind"] == kind and cat_of(c, "calib", cat) == cat]
        scored = []
        for c in pool:
            if "_n" not in c: c["_n"] = c["tokens"] if kind != "chat" else len(ids_of(prompt_for(c, "calib")))
            n = c["_n"]
            if kind == "text":
                cut_ok = c["sid"] in ("pre1929", "loc", "bhl", "usgpo", "regulations", "uk_hansard", "eurlex", "pressbooks", "oercommons", "wikiteam") or c["sid"].startswith("wikisource")
                if 0.7 * L <= n <= 1.4 * L: dist = abs(np.log(n / L)); mode = "whole"
                elif cut_ok and n > 1.4 * L: dist = 0.25; mode = "cut"
                else: continue
            else:
                if 0.7 * L <= n <= 1.4 * L: dist = abs(np.log(n / L)); mode = "whole"
                elif n > 1.4 * L and L >= 20000: dist = 0.3; mode = "cut"
                else: continue
            scored.append((srccount[cat][c["sid"]] + RNG.random() * 0.9, dist + RNG.random() * 0.08, c, mode))
        if not scored: short[cat] += 1; continue
        scored.sort(key=lambda t: (t[0], t[1]))
        done = False
        for _, _, c, mode in scored[:40]:
            prompt = prompt_for(c, "calib")
            if mode == "cut":
                if kind == "text": prompt, n = cut_text(prompt, L, RNG, c["_n"])
                else: prompt, n = cut_chat(prompt, L)
                if not prompt: continue
            d = try_accept(c, "calib", cat, prompt, slot_tokens=L, slot_orig=sl["orig"], mode=mode)
            if d: docs.append(d); srccount[cat][c["sid"]] += 1; done = True; break
        if not done: short[cat] += 1
    print("calib docs", len(docs), "unfilled slots", dict(short), flush=True)
    return docs


# ------------------------------------------------------------------ output
def write_set(name, docs, tag):
    od = f"{a.out}/{tag}/docs"; os.makedirs(od, exist_ok=True)
    docs = sorted(docs, key=lambda d: (-d["tokens"], d["uid"])); chunks = [[]]; acc = 0
    for d in docs:
        if chunks[-1] and (acc >= a.chunk_tokens or (d["tokens"] < DEEP < chunks[-1][-1]["tokens"])): chunks.append([]); acc = 0
        chunks[-1].append(d); acc += d["tokens"]
    for i, d in enumerate(docs): d["xg_id"] = f"jn{tag}-{i:04d}"
    def wr(path, items, with_prompt):
        with open(path + ".part", "w") as f:
            for d in items:
                row = {"source": d["source"], "category": d["category"], "kind": d["kind"], "xg_id": d["xg_id"], "cell": d["cell"], "tokens": d["tokens"], "gen_rows": d["gen_rows"]}
                if with_prompt: row["prompt"] = d["prompt"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(path + ".part", path)
    info = []; allitems = []
    for k, ch in enumerate(chunks):
        fn = f"xg-fin.c{k}.jsonl"; items = [dict(d, chunk=k) for d in ch]
        wr(f"{od}/{fn}", items, True); wr(f"{od}/{fn}.meta.jsonl", items, False)
        info.append({"k": k, "file": fn, "docs": len(ch), "tokens": sum(d["tokens"] for d in ch), "max_tokens": max(d["tokens"] for d in ch), "rows": sum(d["tokens"] - 1 for d in ch), "gen_rows": sum(d["gen_rows"] for d in ch)})
        allitems += items
    wr(f"{od}/xg-fin.jsonl", allitems, True); wr(f"{od}/xg-fin.jsonl.meta.jsonl", allitems, False)
    json.dump(info, open(f"{od}/xg-fin.chunks.json", "w"), indent=1)
    cats = collections.defaultdict(lambda: [0, 0, 0])
    for d in docs: c = cats[d["category"]]; c[0] += 1; c[1] += d["tokens"]; c[2] += d["gen_rows"]
    st = {"set": name, "docs": len(docs), "tokens": sum(d["tokens"] for d in docs), "gen_rows": sum(d["gen_rows"] for d in docs), "max_tokens": max(d["tokens"] for d in docs),
          "categories": {k: {"docs": v[0], "tokens": v[1], "gen_rows": v[2]} for k, v in sorted(cats.items())}, "chunks": info}
    json.dump(st, open(f"{od}/xg-fin.stats.json", "w"), indent=1)
    with open(f"{a.out}/{tag}.manifest.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps({k: d[k] for k in d if k != "prompt"}, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in st.items() if k != "chunks"}, indent=1), flush=True)
    print("chunks:", [(c["k"], c["docs"], c["tokens"], c["max_tokens"]) for c in info], flush=True)


if __name__ == "__main__":
    t0 = time.time(); out = {}
    if "ood" in a.only: out["ood"] = build_ood()
    if "gap" in a.only: out["gap"] = build_gap()
    if "calib" in a.only: out["calib"] = build_calib()
    for tag, docs in out.items(): write_set({"calib": "JN-calib", "gap": "JN-gap", "ood": "JN-ood"}[tag], docs, tag)
    print("rejections:", dict(REJ), f"({time.time() - t0:.0f}s)")
