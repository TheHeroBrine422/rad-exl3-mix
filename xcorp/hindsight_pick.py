#!/usr/bin/env python3
"""hindsight_pick.py VIEW_DIR TARGETS.json [--per 3] -- 12-01: for each known later improvement, pick view chunks whose sessions all
predate its discovery and that discuss the problem (most problem-term hits). The hindsight test asks the reviewer (no answer given)
to propose better approaches and checks whether it re-derives the known answer."""
import argparse, glob, json, os, re
ROOTS = ["/root/.pi/agent/sessions", "/workspace/pi-sessions"]
_L = {}
def ev_time(ref):
    """the raw event's own timestamp (a session file's name is only its START: the lead session runs for weeks)"""
    m = re.match(r"(.+?\.jsonl):L(\d+):", ref or "")
    if not m: return None
    p = next((os.path.join(r, m.group(1)) for r in ROOTS if os.path.exists(os.path.join(r, m.group(1)))), None)
    if not p: return None
    if p not in _L:
        if len(_L) > 8: _L.clear()
        _L[p] = open(p, encoding="utf-8", errors="replace").read().split("\n")
    try: return json.loads(_L[p][int(m.group(2)) - 1]).get("timestamp", "")[:16]
    except Exception: return None
TS = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})")
ap = argparse.ArgumentParser(); ap.add_argument("view"); ap.add_argument("targets"); ap.add_argument("--per", type=int, default=3); a = ap.parse_args()
T = json.load(open(a.targets)); chunks = []
for f in sorted(glob.glob(os.path.join(a.view, "chunks", "*.json"))):
    c = json.load(open(f))
    if c["class"] not in ("lead", "worker"): continue
    last = ev_time(c["view_items"][-1]["ref"]) if c.get("view_items") else None
    chunks.append((c["chunk_id"], c["class"], last, c["prompt"]))
out = {}
for t in T:
    sc = []
    for cid, cls, last, p in chunks:
        if not last or last >= t["found"] or cls not in ("lead", "worker"): continue
        if any(k.lower() in p.lower() for k in t.get("answer_terms", [])): continue      # the answer is already in the chunk: a leak
        n = sum(p.count(k) for k in t["problem_terms"])
        if n: sc.append((n, cid, last))
    sc.sort(reverse=True); out[t["id"]] = [{"chunk": c, "hits": n, "latest_session": l} for n, c, l in sc[:a.per]]
print(json.dumps(out, indent=1))
