#!/usr/bin/env python3
"""Model-free classifier for the audit inventory: label sessions by their FIRST user task.

Loads pisess.py by path, renders active branches, dedupes exact turns globally like
audit_inventory_dedupe.py, and reports deduped chars/tokens by class. No session text is
printed. Classes:
  watchdog   - watchdog cycle / test / nightcheck prompts
  mining     - routine mining extractor / merge / miner prompts (triage-only)
  idea       - idea/paper/critique passes kept in the audit
  worker     - normal worker briefs (wNNN); brief title can refine later
  lead       - direct lead/user sessions
"""
import argparse, collections, glob, hashlib, importlib.util, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
PISESS_PATH = os.path.join(HERE, "pisess.py")


def first_user_text(path):
    try:
        with open(path, errors="replace") as f:
            for i, line in enumerate(f):
                if i > 500:
                    break
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                m = e.get("message") or {}
                if m.get("role") != "user":
                    continue
                c = m.get("content")
                if isinstance(c, list):
                    c = " ".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
                return (c or "")[:2000]
    except Exception:
        pass
    return ""


def classify(text):
    s = text.lower()
    if "watchcycle-task" in s or "watchdog.js" in s or "nightcheck.sh" in s or "bin/watch.py" in s:
        return "watchdog"
    if ("papers/ideas" in s or "ideasrun" in s or "idea-brief" in s or "idea pass" in s
            or "review-2026-11-02" in s or "critique-brief" in s or "digest-brief" in s):
        return "idea"
    if ("rad-local/mine" in s or "local/mine" in s or "minepass" in s or "minq" in s
            or "usagelog" in s or "pi-capped" in s or "nightmine" in s or " mining " in s):
        return "mining"
    if "workers/instr3" in s or "workers/instr" in s:
        return "worker"
    return "lead"


def new_acc():
    return {"files": 0, "usable": 0, "turns": 0, "dups": 0,
            "chars": collections.Counter()}


def count_turn(acc, tu):
    for m in tu:
        r = m.get("role", "?")
        c = m.get("content") or ""
        if isinstance(c, list):
            c = "".join(str(x) for x in c)
        acc["chars"][r] += len(c)
        if r == "assistant":
            acc["chars"]["assistant_thinking"] += len(m.get("reasoning_content") or "")
            acc["chars"]["assistant_toolargs"] += sum(
                len(json.dumps(t.get("function", {}).get("arguments", ""))) for t in m.get("tool_calls", []))
    acc["turns"] += 1


def finish(acc, cpt):
    ch = acc["chars"]
    audit = sum(ch.get(k, 0) for k in ("user", "assistant", "assistant_thinking",
                                      "assistant_toolargs", "tool", "system"))
    return {**{k: v for k, v in acc.items() if k != "chars"},
            "audit_chars": audit, "tokens_est": int(audit / cpt),
            "hours_at_2k_s": round(audit / cpt / 2000 / 3600, 2),
            "chars": dict(ch)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--cpt", type=float, default=3.6)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("pi_session_render", PISESS_PATH)
    pisess = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pisess)

    seen = set()
    accs = collections.defaultdict(new_acc)
    total = new_acc()
    for root in a.roots:
        for path in glob.glob(f"{root}/**/*.jsonl", recursive=True):
            cls = classify(first_user_text(path))
            accs[cls]["files"] += 1
            total["files"] += 1
            try:
                E = []
                with open(path, errors="replace") as f:
                    for line in f:
                        try:
                            E.append(json.loads(line))
                        except Exception:
                            pass
                msgs, tools = pisess.convert(pisess.active_path(E), 16000)
            except Exception:
                continue
            if not any(m.get("role") == "assistant" for m in msgs):
                continue
            accs[cls]["usable"] += 1
            total["usable"] += 1
            ntools = sum(len(json.dumps(t)) for t in tools)
            for tu in pisess.turns(msgs):
                h = hashlib.sha256(json.dumps(tu, sort_keys=True).encode()).hexdigest()
                if h in seen:
                    accs[cls]["dups"] += 1
                    total["dups"] += 1
                    continue
                seen.add(h)
                count_turn(accs[cls], tu)
                count_turn(total, tu)
                accs[cls]["chars"]["system"] += ntools
                total["chars"]["system"] += ntools
    out = {"by_class": {k: finish(v, a.cpt) for k, v in accs.items()},
           "total": finish(total, a.cpt), "chars_per_token": a.cpt}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
