#!/usr/bin/env python3
"""audit_inventory.py SESSION_DIRS... -- cheap, model-free inventory for the 11-28 project-history audit.

Walks every *.jsonl under the given session roots, parses JSONL, follows the same active-branch and message filters as
corpora/xcorp/pisess.py (convert + active_path), and reports character counts by role/modality. No session text is printed.
Token estimates use a configurable chars/token ratio (default 3.6, typical for mixed English/code/tool traces with the
Qwen tokenizer); calibrate against a sample with XCORP_TOKENIZER if available. Output JSON to stdout.
"""
import argparse, collections, glob, importlib.util, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
PISESS_PATH = os.path.join(HERE, "pisess.py")


def texts(c):
    if isinstance(c, str): return c
    return "\n".join(p.get("text", "") if p.get("type") == "text" else "[image]" for p in c or [] if isinstance(p, dict))


def lengths(path, inv, seen_files, pisess):
    inv["files_total"] += 1
    try:
        E = []
        with open(path, errors="replace") as f:
            for l in f:
                try: E.append(json.loads(l))
                except Exception: pass
        msgs, tools = pisess.convert(pisess.active_path(E), 16000)
    except Exception as e:
        inv["files_failed"] += 1; return
    if not any(m["role"] == "assistant" for m in msgs):
        inv["files_no_assistant"] += 1; return
    inv["files_usable"] += 1
    for m in msgs:
        r = m["role"]
        c = m.get("content") or ""
        if isinstance(c, list): c = "".join(str(x) for x in c)
        n = len(c)
        inv["chars"][r] += n
        if r == "assistant":
            inv["chars"]["assistant_thinking"] += len(m.get("reasoning_content") or "")
            inv["chars"]["assistant_toolargs"] += sum(len(json.dumps(t.get("function", {}).get("arguments", ""))) for t in m.get("tool_calls", []))
        if n > 0: inv["msgs"][r] += 1
    inv["chars"]["system"] += sum(len(json.dumps(t)) for t in tools)
    inv["chars"]["chat"] += sum(len(json.dumps(m)) for m in msgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--cpt", type=float, default=3.6)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("pi_session_render", PISESS_PATH)
    pisess = importlib.util.module_from_spec(spec); spec.loader.exec_module(pisess)
    inv = {"files_total": 0, "files_usable": 0, "files_no_assistant": 0, "files_failed": 0,
           "chars": collections.Counter(), "msgs": collections.Counter(), "roots": a.roots}
    seen = set()
    for root in a.roots:
        for p in glob.glob(f"{root}/**/*.jsonl", recursive=True):
            lengths(p, inv, seen, pisess)
    ch = inv["chars"]
    audit = ch["user"] + ch["assistant"] + ch["assistant_thinking"] + ch["assistant_toolargs"] + ch["tool"] + ch["system"]
    inv["chars"] = dict(ch); inv["msgs"] = dict(inv["msgs"])
    inv["chars_per_token"] = a.cpt
    inv["tokens_est"] = int(audit / a.cpt)
    inv["hours_at_2k_s"] = round(inv["tokens_est"] / 2000 / 3600, 2)
    print(json.dumps(inv, indent=1))


if __name__ == "__main__":
    main()
