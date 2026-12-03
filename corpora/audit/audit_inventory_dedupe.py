#!/usr/bin/env python3
"""audit_inventory_dedupe.py SESSION_DIRS... [--cpt 3.6] -- model-free audit-corpus inventory with mining-style turn dedupe.

Loads pisess.py by path (no sys.path shadowing), renders active branches exactly like corpora/xcorp/pisess.py, skips duplicate
turn hashes across all roots, and reports characters/tokens by category (lead / subagent / print-mode) and role.
No session text is printed or sent anywhere.
"""
import argparse, collections, glob, hashlib, importlib.util, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
PISESS_PATH = os.path.join(HERE, "pisess.py")


def category(root, path):
    rel = os.path.relpath(path, root)
    if rel.startswith(".."):
        return "other"
    parts = rel.split(os.sep)
    if parts[0].startswith("--tmp--") or parts[0].startswith("--root-tmp--"):
        return "print_mode"
    if len(parts) > 2:
        return "subagent"
    return "lead"


def count_msgs(msgs, acc):
    for m in msgs:
        r = m["role"]
        c = m.get("content") or ""
        if isinstance(c, list): c = "".join(str(x) for x in c)
        acc["chars"][r] += len(c)
        if r == "assistant":
            acc["chars"]["assistant_thinking"] += len(m.get("reasoning_content") or "")
            acc["chars"]["assistant_toolargs"] += sum(len(json.dumps(t.get("function", {}).get("arguments", ""))) for t in m.get("tool_calls", []))
        acc["msgs"][r] += 1


def new_acc():
    return {"files": 0, "files_usable": 0, "turns": 0, "turns_dup": 0,
            "chars": collections.Counter(), "msgs": collections.Counter()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--cpt", type=float, default=3.6)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("pi_session_render", PISESS_PATH)
    pisess = importlib.util.module_from_spec(spec); spec.loader.exec_module(pisess)
    seen = set()
    cats = collections.defaultdict(new_acc)
    total = new_acc()
    for root in a.roots:
        for path in glob.glob(f"{root}/**/*.jsonl", recursive=True):
            cat = category(root, path)
            cats[cat]["files"] += 1; total["files"] += 1
            try:
                E = []
                with open(path, errors="replace") as f:
                    for line in f:
                        try: E.append(json.loads(line))
                        except Exception: pass
                msgs, tools = pisess.convert(pisess.active_path(E), 16000)
            except Exception:
                continue
            if not any(m["role"] == "assistant" for m in msgs):
                continue
            cats[cat]["files_usable"] += 1; total["files_usable"] += 1
            n_tools = sum(len(json.dumps(t)) for t in tools)
            for tu in pisess.turns(msgs):
                h = hashlib.sha256(json.dumps(tu, sort_keys=True).encode()).hexdigest()
                if h in seen:
                    cats[cat]["turns_dup"] += 1; total["turns_dup"] += 1
                    continue
                seen.add(h)
                cats[cat]["turns"] += 1; total["turns"] += 1
                count_msgs(tu, cats[cat]); count_msgs(tu, total)
                cats[cat]["chars"]["system"] += n_tools; total["chars"]["system"] += n_tools

    def finish(acc):
        ch = acc["chars"]
        part = sum(ch[k] for k in ("user", "assistant", "assistant_thinking", "assistant_toolargs", "tool", "system"))
        return {**{k: v for k, v in acc.items() if k != "chars" and k != "msgs"},
                "chars": dict(ch), "msgs": dict(acc["msgs"]), "audit_chars": part,
                "tokens_est": int(part / a.cpt), "hours_at_2k_s": round(part / a.cpt / 2000 / 3600, 2)}
    out = {"by_category": {k: finish(v) for k, v in cats.items()}, "total": finish(total), "chars_per_token": a.cpt}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
