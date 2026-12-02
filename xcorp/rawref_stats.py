#!/usr/bin/env python3
"""rawref_stats.py RESULTS_DIR [OUT.json] -- 12-01: how big are the raw spans the reviewer asks for, do they resolve, and would a grep
on the card's what_to_check find the evidence (span + context) cheaply? Decides span/grep vs windowed filter for the follow-up turn."""
import json, glob, os, re, sys, collections
ROOTS = ["/root/.pi/agent/sessions", "/workspace/pi-sessions"]
REF = re.compile(r"^(?P<file>.+?\.jsonl):L(?P<line>\d+):ev=(?P<ev>[^:]+)(?::call=(?P<call>[^:]+))?:field=(?P<field>[^:]+)(?::chars=(?P<a>\d+)-(?P<b>\d+))?")
STOP = set("the a an of to in and or for is was are be with on at by from that this which what whether did does check if it its as not".split())
_cache = {}

def lines_of(path):
    if path not in _cache:
        if len(_cache) > 64: _cache.clear()
        _cache[path] = open(path, encoding="utf-8", errors="replace").read().split("\n")
    return _cache[path]

def field(obj, path):
    for part in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        if part.startswith("["): obj = obj[int(part[1:-1])]
        else: obj = obj[part]
    return obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)

def resolve(ref):
    m = REF.match(ref)
    if not m: return None, "unparsed"
    p = next((os.path.join(r, m["file"]) for r in ROOTS if os.path.exists(os.path.join(r, m["file"]))), None)
    if not p: return None, "no_file"
    L = lines_of(p); i = int(m["line"]) - 1
    if i >= len(L): return None, "no_line"
    try: ev = json.loads(L[i])
    except Exception: return None, "bad_json"
    try: txt = field(ev, m["field"])
    except Exception: return None, "no_field"
    a, b = (int(m["a"]), int(m["b"])) if m["a"] else (0, len(txt))
    return (txt, a, b), "ok"

def terms(q):
    t = re.findall(r"[A-Za-z_][\w./-]{3,}|\d[\w.+-]*", q or "")
    return [x for x in dict.fromkeys(t) if x.lower() not in STOP][:12]

def main():
    out = {"refs": 0, "status": collections.Counter(), "span_chars": [], "whole_field": 0, "grep": collections.Counter(), "grep_ctx_chars": []}
    for f in glob.glob(os.path.join(sys.argv[1], "*.json")):
        for c in json.load(open(f)).get("cards", []):
            for r in c.get("raw_refs_needed") or []:
                if not isinstance(r, dict): continue
                out["refs"] += 1
                res, st = resolve(r.get("ref", "")); out["status"][st] += 1
                if not res: continue
                txt, a, b = res; span = max(0, min(b, len(txt)) - a); out["span_chars"].append(span)
                if a == 0 and b >= len(txt) - 1: out["whole_field"] += 1
                ts = terms(r.get("what_to_check", "") + " " + r.get("why", ""))
                hits = [m.start() for t in ts for m in re.finditer(re.escape(t), txt)]
                if span <= 8000: out["grep"]["small_span_no_grep_needed"] += 1
                elif hits:
                    out["grep"]["big_span_grep_hits"] += 1
                    # context window around hits, merged
                    iv = sorted((max(0, h - 1500), h + 1500) for h in hits); tot = 0; cur = None
                    for x, y in iv:
                        if cur and x <= cur[1]: cur[1] = max(cur[1], y)
                        else:
                            if cur: tot += cur[1] - cur[0]
                            cur = [x, y]
                    tot += cur[1] - cur[0]; out["grep_ctx_chars"].append(min(tot, span))
                else: out["grep"]["big_span_no_hit"] += 1
    s = sorted(out["span_chars"]); g = sorted(out["grep_ctx_chars"])
    pct = lambda v: {q: v[int(q / 100 * (len(v) - 1))] for q in (10, 25, 50, 75, 90, 99)} if v else {}
    res = {"refs": out["refs"], "status": dict(out["status"]), "whole_field_refs": out["whole_field"], "span_chars_pct": pct(s),
           "span_over_8k": sum(x > 8000 for x in s), "span_over_60k": sum(x > 60000 for x in s), "grep": dict(out["grep"]), "grep_ctx_chars_pct": pct(g),
           "grep_ctx_over_60k": sum(x > 60000 for x in g)}
    print(json.dumps(res, indent=1))
    if len(sys.argv) > 2: json.dump(res, open(sys.argv[2], "w"), indent=1)

if __name__ == "__main__": main()
