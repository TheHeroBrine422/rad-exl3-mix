#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""src252.py -- w252 (V3.1 report-only read sets JN-calib / JN-gap / JN-ood): the source registry, record adapters and the candidate fetcher.

Runs on colo (python3 -I /data/xgap/w252/code/src252.py SRC... [--cap N] [--probe]); needs /data/xgap/code (corpora/xgap/, corpora/xcorp/: render + sessfmt + tool helpers).
A source is one public HF dataset (or config / file family) that is NOT in calib / xcorp-v1 / xgap-v1. Files are streamed (HfFileSystem range reads), in
seeded random order, at most `per_file` accepted documents per file so every source draws from several shards. Records -> documents (adapters) -> rendered
exactly as xgap does (corpora/xgap/common.render_chat: Qwen3.8 chat template, thinking on iff an assistant turn has reasoning) -> Qwen tokens counted -> filters
(special tokens, repetitive, licence, token range) -> OUT/cand/<sid>.jsonl lines {sid, set_use, source, kind, tokens, prompt, lang, lic, extra, file}.
Restartable: a source with cand/<sid>.stats.json is skipped; .part then rename."""
import argparse, ast, collections, difflib, gzip, hashlib, io, json, lzma, os, random, re, sys, tempfile, time

OUT = os.environ.get("W252_OUT", "/data/xgap/w252")
sys.path[:0] = ["/data/xgap/code/xgap", "/data/xgap/code/xcorp"]
os.environ.setdefault("XGAP_ROOT", "/data/xgap/v1")
from common import render_chat, has_special, repetitive, licence_ok, tok, ntok      # noqa: E402
import build as xb                                                                  # noqa: E402  (corpora/xcorp/build.py: _tc, _tools, split_think, TOOLCALL, _call)
SEED = 252


def meta_of(r):
    m = r.get("metadata")
    if isinstance(m, str):
        try: m = json.loads(m)
        except Exception:
            try: m = ast.literal_eval(m)
            except Exception: m = {}
    return m if isinstance(m, dict) else {}


def js(v):
    """a field that is a JSON string in some files and already a list / dict in others"""
    if isinstance(v, str):
        try: return json.loads(v)
        except Exception:
            try: return ast.literal_eval(v)
            except Exception: return None
    return v


def text_doc(text, lic=None, lang=None, **extra):
    if not text or not text.strip(): return None, "empty"
    if lic is not None and not licence_ok(lic): return None, "licence"
    return [{"kind": "text", "text": text, "lic": lic, "lang": lang, "extra": extra}]


def chat_doc(msgs, tools, lic, lang, **extra):
    return [{"kind": "chat", "msgs": msgs, "tools": tools, "lic": lic, "lang": lang, "extra": extra}]


# ------------------------------------------------------------------ text adapters
def ad_commonpile(r, s):
    m = meta_of(r); lic = m.get("license") or m.get("licence")
    if s.get("english_only") and m.get("language") not in (None, "en", "eng"): return None, "lang"
    if m.get("license_type") not in (None, "permissive") and s.get("permissive_only", True): return None, "licence-type"
    return text_doc(r.get("text"), lic or s.get("lic"), s.get("lang", "en"), title=m.get("title"))


def ad_c4(r, s): return text_doc(r.get("text"), "odc-by (C4)", "en")


def ad_hplt(r, s):
    if r.get("filter") not in (None, "keep"): return None, "filter"
    lg, pr = r.get("lang") or [], r.get("prob") or []
    if not lg or lg[0] != s["lang"] or (len(pr) and pr[0] < 0.9): return None, "lang"
    return text_doc(r.get("text"), "cc0-1.0 (HPLT 2.0 cleaned; no claim of ownership of the crawled text)", s["lang"])


def ad_wikisource(r, s): return text_doc(f"{r.get('title', '')}\n\n{r.get('text') or ''}", "cc-by-sa-3.0 / gfdl", s.get("lang"), title=r.get("title"))


PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense", "cc0-1.0", "0bsd", "zlib", "bsl-1.0"}


def ad_commitfile(r, s):
    if (r.get("license") or "").lower() not in PERMISSIVE: return None, "licence"
    c = r.get("new_contents") or ""
    if not c.strip(): return None, "empty"
    return text_doc(f"# {r.get('new_file', '')}\n{c}", r.get("license") or "mit (commitpackft record)", r.get("lang"), repos=(r.get("repos") or "")[:80])


def ad_commitdiff(r, s):
    if (r.get("license") or "").lower() not in PERMISSIVE: return None, "licence"
    o, n = r.get("old_contents") or "", r.get("new_contents") or ""
    if not n.strip() or o == n: return None, "empty"
    d = "".join(difflib.unified_diff(o.splitlines(True), n.splitlines(True), f"a/{r.get('old_file')}", f"b/{r.get('new_file')}", n=3))
    if len(d) < 200: return None, "short"
    head = f"commit {r.get('commit', '')}\n\n    {(r.get('subject') or '').strip()}\n\n"
    return text_doc(head + f"diff --git a/{r.get('old_file')} b/{r.get('new_file')}\n" + d, r.get("license") or "mit (commitpackft record)", r.get("lang"), kind="diff")


def ad_vault(r, s):
    code = r.get("code") or ""
    if not code.strip(): return None, "empty"
    return text_doc(f"# {r.get('identifier') or r.get('path') or ''} ({r.get('repo') or ''})\n{code}", "mit (the-vault; repo licences permissive)", r.get("language"))


def ad_ghcode(r, s):
    lic = (r.get("license") or "").lower()
    if lic not in PERMISSIVE: return None, "licence"
    c = r.get("code") or ""
    if not c.strip(): return None, "empty"
    return text_doc(f"# {r.get('path', '')}\n{c}", lic, r.get("language"), repo=r.get("repo_name"))


def ad_finepdf(r, s):
    if r.get("language") != "eng_Latn" or r.get("full_doc_lid") != "eng_Latn" or float(r.get("full_doc_lid_score") or 0) < 0.95: return None, "lang"
    return text_doc(r.get("text"), "odc-by (FinePDFs-edu; CommonCrawl ToU)", "en")


def ad_eurlex(r, s):
    return text_doc((r.get("title") + "\n\n" if r.get("title") else "") + (r.get("text") or ""), "cc-by-4.0 (EUR-Lex via eurlex_resources)", r.get("language"), celex=r.get("celex_id"))


def ad_owm(r, s): return text_doc(r.get("text"), "odc-by (OpenWebMath; CommonCrawl ToU)", "en")


def ad_numina(r, s):
    p, sol = (r.get("problem") or "").strip(), (r.get("solution") or "").strip()
    if not p or not sol or sol.lower() in ("na", "n/a"): return None, "empty"
    return text_doc(f"{p}\n\n{sol}", "apache-2.0 (NuminaMath-1.5)", "en", src=r.get("source"))


# ------------------------------------------------------------------ chat adapters
def oai_msgs(raw):
    out = []
    for m in raw or []:
        role = m.get("role"); c = m.get("content")
        if isinstance(c, list): c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type", "text") == "text")
        elif c is not None and not isinstance(c, str): c = json.dumps(c, ensure_ascii=False)
        c = c or ""
        if role == "assistant":
            tc = []
            for t in m.get("tool_calls") or []:
                f = t.get("function", t); tc.append(xb._tc(f.get("name"), f.get("arguments", {})))
            mm = {"role": "assistant", "content": c}
            rc = m.get("reasoning_content") or m.get("reasoning")
            if rc: mm["reasoning_content"] = rc.strip()
            mm = xb.split_think(mm)
            if tc: mm["tool_calls"] = tc
            out.append(mm)
        elif role in ("user", "system", "tool"): out.append({"role": role, "content": c})
    return out


def shape_ok(msgs, need_assistant_chars=100):
    body = [m for m in msgs if m["role"] != "system"]
    if not body or body[0]["role"] != "user" or not body[0]["content"].strip(): return False
    if not any(m["role"] == "assistant" for m in body): return False
    return sum(len(m["content"]) + 40 * len(m.get("tool_calls", [])) for m in body if m["role"] == "assistant") >= need_assistant_chars


def ad_ultrachat(r, s):
    msgs = oai_msgs(r.get("messages"))
    return chat_doc(msgs, None, "mit (UltraChat 200k)", "en", turns=len(msgs)) if shape_ok(msgs) else (None, "shape")


def ad_nemo_pt(r, s):
    if s.get("cats") and r.get("category") not in s["cats"]: return None, "category"
    msgs = oai_msgs(js(r.get("messages")))
    msgs = [m for m in msgs if not (m["role"] == "system" and not m["content"].strip())]
    if not shape_ok(msgs, 200): return None, "shape"
    if any(m["role"] == "tool" for m in msgs): return None, "tool"
    return chat_doc(msgs, None, "cc-by-4.0 (Nemotron-Post-Training-Dataset-v1)", "en", sub=r.get("category"), reasoning=r.get("reasoning"))


def ad_openai_tools(r, s):
    """Toucan / Nemotron-Agentic: OpenAI-style messages (assistant tool_calls, tool turns) + tools"""
    msgs = oai_msgs(js(r.get("messages")))
    tr = r.get("tools") or r.get("available_tools")
    tools = xb._tools(js(tr) or []) if tr else []
    msgs = [m for m in msgs if not (m["role"] == "system" and not m["content"].strip())]
    if not shape_ok(msgs, 20) or not tools: return None, "shape"
    if not any(m.get("tool_calls") for m in msgs) or not any(m["role"] == "tool" for m in msgs): return None, "no-tool-calls"
    if any(m["role"] == "tool" and not m["content"].strip() for m in msgs): return None, "empty-tool"
    return chat_doc(msgs, tools, s["lic"], "en", n_tools=len(tools))


def ad_hermes_rt(r, s):
    """interstellarninja/hermes_reasoning_tool_use: from/value turns, <think> + <tool_call> in gpt turns, tools = list of bare definitions"""
    conv = js(r.get("conversations")) or []
    tools = xb._tools(js(r.get("tools")) or [])
    msgs = []
    for m in conv:
        f, v = m.get("from"), m.get("value") or ""
        if f == "system": continue            # the format boilerplate (tool list in the system prompt) is the template's now, as xgap does for Hermes
        if f == "human": msgs.append({"role": "user", "content": v})
        elif f == "gpt":
            mm = xb.split_think({"role": "assistant", "content": v})
            c = mm["content"]; calls = xb.TOOLCALL.findall(c)
            if "<tool_call>" in c and len(calls) != c.count("<tool_call>"): return None, "malformed"
            if calls:
                try: mm["tool_calls"] = [xb._call(x) for x in calls]
                except Exception: return None, "malformed"
                mm["content"] = xb.TOOLCALL.sub("", c).strip()
            msgs.append(mm)
        elif f == "tool": msgs.append({"role": "tool", "content": re.sub(r"</?tool_response>", "", v).strip()})
    if not tools or not shape_ok(msgs, 20): return None, "shape"
    return chat_doc(msgs, tools, "apache-2.0 (hermes_reasoning_tool_use; xlam-derived prompts, see its card)", "en")


def ad_aya_coll(r, s):
    q, a = (r.get("inputs") or "").strip(), (r.get("targets") or "").strip()
    if not q or not a or len(a) < 40: return None, "thin"
    return chat_doc([{"role": "user", "content": q}, {"role": "assistant", "content": a}], None, "apache-2.0 (aya_collection_language_split)", r.get("language") or s.get("lang"))


def ad_arena(r, s):
    side = "a" if int(hashlib.md5(str(r.get("id", "")).encode()).hexdigest(), 16) % 2 == 0 else "b"
    conv = js(r.get("conversation_" + side)) or []
    msgs = []
    for m in conv:
        c = m.get("content")
        if isinstance(c, list):
            if any(isinstance(x, dict) and (x.get("image") or x.get("mimeType")) for x in c): return None, "image"
            c = "\n".join(x.get("text") or "" for x in c if isinstance(x, dict))
        if m.get("role") in ("user", "assistant"): msgs.append({"role": m["role"], "content": c or ""})
    english = r.get("language") in (None, "English", "en")
    if english != bool(s.get("english")): return None, "english" if english else "non-english"
    return chat_doc(msgs, None, "cc-by-4.0 (arena-human-preference-140k)", r.get("language"), turns=len(msgs)) if shape_ok(msgs) else (None, "shape")


def ad_ccbench(r, s):
    """zai-org/CC-Bench-trajectories: a Claude Code session log (JSON list of events) -> sessfmt (real Claude Code tool schemas where the session's keys fit)"""
    import sessfmt
    ev = js(r.get("trajectory"))
    if not ev: return None, "empty"
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for e in ev: f.write(json.dumps(e) + "\n")
    try: res, why = sessfmt.load_session(f.name)
    finally: os.unlink(f.name)
    if res is None: return None, "session-" + str(why)
    msgs, tools, model, fmt, info = res
    while msgs and msgs[0]["role"] != "user": msgs = msgs[1:]
    if not msgs or not any(m["role"] == "assistant" for m in msgs): return None, "shape"
    return chat_doc(msgs, tools, "mit (CC-Bench-trajectories)", "en", model=r.get("model_name"), task=r.get("task_category"), format=fmt, tools_inferred=bool(info["inferred"]))


def ad_nebius_swe(r, s):
    """nebius/SWE-agent-trajectories: SWE-agent text trajectories (system prompt, user observations, assistant 'ai' turns with the command in the text); no structured tool calls"""
    t = js(r.get("trajectory")) or []
    msgs = []
    for x in t:
        role, text = x.get("role"), x.get("text")
        if role == "system":
            if x.get("system_prompt"): msgs.append({"role": "system", "content": x["system_prompt"]})
        elif role == "user": msgs.append({"role": "user", "content": text or ""})
        elif role == "ai": msgs.append({"role": "assistant", "content": text or ""})
    if not shape_ok(msgs, 200): return None, "shape"
    return chat_doc(msgs, None, "cc-by-4.0 (nebius/SWE-agent-trajectories)", "en", target=r.get("target"), exit=r.get("exit_status"), turns=len(msgs))


ADAPT = {k[3:]: v for k, v in dict(globals()).items() if k.startswith("ad_")}


# ------------------------------------------------------------------ registry
# set_use: which read sets / categories a source's documents can fill (selection applies the length rules).
#   calib: JV31 category (web code tools multilingual qa chat encyclopedic math books reasoning science legal agentic long)
#   gap:   JX31 cell     (long-docs multilingual-text agent-sessions multilingual-chat code-langs long-chat tools-other)
#   ood:   lowres math-latex legal-patent structured rare-code literary verylong
def CP(sid, repo, pat, uses, **kw): return (sid, dict(repo=repo, pat=pat, reader="jsonl", adapter="commonpile", set_use=uses, **kw))


SOURCES = dict([
    CP("cccc", "common-pile/cccc_filtered", r"dolma-cccc-filtered-\d+\.json\.gz", {"calib": "web"}, per_file=70, max_files=8, lic="Creative Commons pages (Common Pile cccc_filtered)", permissive_only=False, max_bytes=60_000_000),
    CP("news", "common-pile/news_filtered", r"news-dolma-\d+\.json\.gz", {"calib": "web"}, per_file=300, max_files=2, max_bytes=80_000_000),
    CP("uspto", "common-pile/uspto_filtered", r"USPTO-\d+\.json\.gz", {"calib": "legal", "gap": "long-docs", "ood": "legal-patent"}, per_file=120, max_files=10, min_tok=400, max_tok=70000, max_bytes=150_000_000),
    CP("usgpo", "common-pile/usgpo_filtered", r"usgpo-\d+\.json\.gz", {"calib": "legal", "gap": "long-docs", "ood": "legal-patent"}, per_file=80, max_files=8, max_tok=250000, max_bytes=200_000_000),
    CP("uk_hansard", "common-pile/uk_hansard_filtered", r"uk_hansard-\d+\.json\.gz", {"gap": "long-docs", "ood": "legal-patent"}, per_file=80, max_files=4, max_tok=130000, max_bytes=150_000_000),
    CP("regulations", "common-pile/regulations_filtered", r"regulations-\d+\.json\.gz", {"calib": "legal", "gap": "long-docs", "ood": "legal-patent"}, per_file=100, max_files=4, max_tok=250000, max_bytes=200_000_000),
    CP("pressbooks", "common-pile/pressbooks_filtered", r"pressbooks-\d+\.json\.gz", {"calib": "science", "gap": "long-docs"}, per_file=200, max_files=1, max_tok=70000, max_bytes=300_000_000),
    CP("oercommons", "common-pile/oercommons_filtered", r"oercommons-\d+\.json\.gz", {"calib": "science", "gap": "long-docs"}, per_file=200, max_files=1, max_tok=70000, max_bytes=300_000_000),
    CP("pre1929", "common-pile/pre_1929_books_filtered", r"public_library_1929_dolma-\d+\.json\.gz", {"calib": "books", "gap": "long-docs", "ood": "verylong"}, per_file=12, max_files=14, max_tok=300000, lic="public domain (pre-1929 books, Common Pile)", book=True, max_bytes=60_000_000),
    CP("loc", "common-pile/library_of_congress_filtered", r"loc_books_dolma-\d+\.json\.gz", {"calib": "books", "gap": "long-docs", "ood": "verylong"}, per_file=12, max_files=12, max_tok=300000, lic="public domain (Library of Congress books, Common Pile)", book=True, max_bytes=60_000_000),
    CP("bhl", "common-pile/biodiversity_heritage_library_filtered", r"biodiversity-heritage-library-\d+\.json\.gz", {"calib": "science", "gap": "long-docs"}, per_file=20, max_files=8, max_tok=100000, book=True, max_bytes=60_000_000),
    CP("wikiteam", "common-pile/wikiteam_filtered", r"wikiteam-\d+\.json\.gz", {"calib": "encyclopedic", "gap": "long-docs"}, per_file=70, max_files=6, max_tok=70000, permissive_only=False, max_bytes=60_000_000),
    CP("foodista", "common-pile/foodista_filtered", r"foodista-dolma-\d+\.json\.gz", {"calib": "encyclopedic"}, per_file=300, max_files=1, permissive_only=False),
    CP("gharchive", "common-pile/github_archive_filtered", r"gharchive-dolma-\d+\.json\.gz", {"calib": "qa"}, per_file=100, max_files=6, permissive_only=True, max_bytes=60_000_000),
    CP("ubuntu_irc", "common-pile/ubuntu_irc_filtered", r"ubuntu-chat-dolma-\d+\.json\.gz", {"calib": "qa", "ood": "structured"}, per_file=80, max_files=3, max_tok=40000, max_bytes=200_000_000),
    CP("html", "common-pile/stackv2_html_filtered", r"stackv2_html-\d+\.json\.gz", {"calib": "code", "ood": "structured"}, per_file=150, max_files=4, max_tok=40000, permissive_only=False, max_bytes=60_000_000),
    CP("youtube", "common-pile/youtube_filtered", r"youtube-commons-\d+\.json\.gz", {"calib": "multilingual", "gap": "multilingual-text"}, per_file=150, max_files=3, max_tok=40000, permissive_only=False, lang="mixed", max_bytes=80_000_000),
    CP("arxiv_abs", "common-pile/arxiv_abstracts_filtered", r"arxiv-abstracts-dolma-\d+\.json\.gz", {"ood": "math-latex"}, per_file=300, max_files=1, max_tok=4000, permissive_only=False, max_bytes=40_000_000),
    ("c4", dict(repo="allenai/c4", files=["en/c4-train.%05d-of-01024.json.gz" % i for i in (7, 311, 702, 1002)], reader="jsonl", adapter="c4", set_use={"calib": "web"}, per_file=150, max_tok=40000, max_bytes=30_000_000)),
    ("owm", dict(repo="open-web-math/open-web-math", pat=r"data/train-000(0[0-9]|1[0-9]|2[0-9])-of-00114.*\.parquet", reader="parquet", adapter="owm", set_use={"calib": "math", "ood": "math-latex"}, per_file=150, max_files=6, max_tok=40000, row_groups=True)),
    ("numina", dict(repo="AI-MO/NuminaMath-1.5", pat=r"data/train-.*\.parquet", reader="parquet", adapter="numina", set_use={"calib": "qa", "ood": "math-latex"}, per_file=300, max_files=3, max_tok=12000, row_groups=True)),
    ("eurlex", dict(repo="joelniklaus/eurlex_resources", pat=r"data/(en|de|fr|es|it|pl)/(directive|decision|regulation|caselaw)\.jsonl\.xz", reader="jsonl", adapter="eurlex", set_use={"calib": "legal", "gap": "long-docs", "ood": "legal-patent"}, per_file=60, max_files=10, max_tok=70000, max_bytes=120_000_000)),
    ("finepdf", dict(repo="HuggingFaceFW/finepdfs-edu", pat=r"data/eng_Latn/train/000_0000[0-9]\.parquet", reader="parquet", adapter="finepdf", set_use={"calib": "science", "gap": "long-docs"}, per_file=130, max_files=4, min_tok=300, max_tok=70000, row_groups=True)),
    ("ghcode", dict(repo="codeparrot/github-code-clean", pat=r"data/train-000[0-9][0-9]-of-00880\.parquet", reader="parquet", adapter="ghcode", set_use={"calib": "code", "gap": "code-langs"}, per_file=150, max_files=12, max_tok=12000, row_groups=True)),
    ("vault", dict(repo="Fsoft-AIC/the-vault-function", pat=r"data/train/full/(python|java|c|cpp|go|rust|javascript|php|ruby|c_sharp)-.*\.parquet", reader="parquet", adapter="vault", set_use={"calib": "code"}, per_file=120, max_files=10, max_tok=8000, row_groups=True)),
])


def hplt(lang, uses, n=2, per_file=40):
    return (f"hplt_{lang}", dict(repo="HPLT/HPLT2.0_cleaned", pat=rf"{lang}(_\d+)?/train-\d+-of-\d+\.parquet", reader="parquet", adapter="hplt", lang=lang, set_use=uses, per_file=per_file, max_files=n, max_tok=40000, row_groups=True))


# multilingual text: the challenge's language set (calib / gap) + the low-resource scripts (ood)
SOURCES.update(dict([hplt(l, {"calib": "multilingual", "gap": "multilingual-text"}, 2, 30) for l in
                     ["ara_Arab", "ces_Latn", "zho_Hans", "dan_Latn", "deu_Latn", "ell_Grek", "pes_Arab", "fra_Latn", "hun_Latn", "ind_Latn", "ita_Latn", "jpn_Jpan", "nld_Latn", "pol_Latn", "por_Latn",
                      "rus_Cyrl", "spa_Latn", "swe_Latn", "tur_Latn", "vie_Latn", "fin_Latn", "heb_Hebr", "hin_Deva", "kor_Hang", "ukr_Cyrl", "tha_Thai", "ben_Beng", "ron_Latn", "bul_Cyrl", "cat_Latn"]]))
SOURCES.update(dict([hplt(l, {"ood": "lowres", "gap": "multilingual-text"}, 1, 25) for l in
                     ["amh_Ethi", "khm_Khmr", "lao_Laoo", "mya_Mymr", "sin_Sinh", "npi_Deva", "guj_Gujr", "pan_Guru", "kan_Knda", "bod_Tibt", "khk_Cyrl", "pbt_Arab", "uig_Arab", "tir_Ethi", "mal_Mlym",
                      "tel_Telu", "ory_Orya", "ckb_Arab", "tam_Taml", "kat_Geor", "hye_Armn", "snd_Arab", "mar_Deva", "tgk_Cyrl", "kir_Cyrl"]]))


def ws(lang): return (f"wikisource_{lang}", dict(repo="wikimedia/wikisource", pat=rf"20231201\.{lang}/train-.*\.parquet", reader="parquet", adapter="wikisource", lang=lang, set_use={"ood": "literary", "gap": "long-docs", "calib": "books"},
                                                 per_file=400, max_files=4, max_tok=70000, row_groups=True))


SOURCES.update(dict([ws(l) for l in ["en", "de", "fr", "es", "it", "ru", "la", "pl", "sv", "he", "zh", "ta", "pt", "nl", "cs", "ca"]]))


def cmt(lang, how, uses, n=60): return (f"commit_{how}_{lang}", dict(repo="bigcode/commitpackft", files=[f"data/{lang}/data.jsonl"], reader="jsonl", adapter="commit" + how, set_use=uses, per_file=n, max_tok=30000, max_bytes=40_000_000))


RARE = ["racket", "idris", "agda", "nix", "vhdl", "systemverilog", "prolog", "scheme", "common-lisp", "clojure", "elm", "purescript", "nimrod", "crystal", "groovy", "emacs-lisp", "tcl", "awk", "powershell",
        "standard-ml", "smalltalk", "forth", "apl", "coffeescript", "haxe", "pascal", "solidity", "gdscript", "glsl", "mathematica", "sas", "stata", "viml", "assembly", "cuda", "vala"]
COMMON = ["python", "javascript", "java", "c", "c++", "c#", "go", "rust", "php", "ruby", "typescript", "kotlin", "swift", "scala", "shell", "sql", "lua", "r", "perl", "haskell"]
STRUCT = ["json", "yaml", "xml", "toml", "ini", "csv", "dockerfile", "makefile", "cmake", "tex", "markdown", "restructuredtext", "protocol-buffer", "graphql", "nginx", "hcl", "gettext-catalog", "svg"]
for l in RARE: SOURCES.update([cmt(l, "file", {"ood": "rare-code", "gap": "code-langs", "calib": "code"}, 30)])
for l in COMMON: SOURCES.update([cmt(l, "file", {"gap": "code-langs", "calib": "code"}, 60)])
for l in STRUCT: SOURCES.update([cmt(l, "file", {"ood": "structured", "gap": "code-langs", "calib": "code"} if l != "tex" else {"ood": "math-latex", "gap": "code-langs"}, 30)])
for l in ["python", "javascript", "java", "c", "go", "rust", "c++", "ruby", "php", "typescript"]: SOURCES.update([cmt(l, "diff", {"ood": "structured"}, 12)])


# chat
def CH(sid, repo, pat, ad, uses, reader="parquet", **kw): return (sid, dict(repo=repo, pat=pat, reader=reader, adapter=ad, set_use=uses, **kw))


SOURCES.update(dict([
    CH("ultrachat", "HuggingFaceH4/ultrachat_200k", r"data/train_sft-.*\.parquet", "ultrachat", {"calib": "chat", "gap": "long-chat"}, per_file=700, max_files=2, max_tok=30000, row_groups=True),
    CH("nemo_stem", "nvidia/Nemotron-Post-Training-Dataset-v1", r"data/stem-0000[0-9]-of-.*\.parquet", "nemo_pt", {"calib": "reasoning", "gap": "long-chat"}, per_file=200, max_files=4, max_tok=40000, row_groups=True),
    CH("nemo_math", "nvidia/Nemotron-Post-Training-Dataset-v1", r"data/math-0000[0-9]-of-.*\.parquet", "nemo_pt", {"calib": "reasoning", "gap": "long-chat"}, per_file=200, max_files=4, max_tok=40000, row_groups=True),
    CH("nemo_code", "nvidia/Nemotron-Post-Training-Dataset-v1", r"data/code-0000[0-9]-of-.*\.parquet", "nemo_pt", {"calib": "reasoning", "gap": "long-chat"}, per_file=200, max_files=4, max_tok=40000, row_groups=True),
    CH("nemo_agentic_tools", "nvidia/Nemotron-Agentic-v1", r"data/tool_calling\.jsonl", "openai_tools", {"calib": "tools", "gap": "tools-other"}, reader="jsonl", per_file=500, max_files=1, max_tok=30000, lic="cc-by-4.0 (Nemotron-Agentic-v1)", max_bytes=300_000_000),
    CH("nemo_agentic_inter", "nvidia/Nemotron-Agentic-v1", r"data/interactive_agent\.jsonl", "openai_tools", {"calib": "agentic", "gap": "agent-sessions"}, reader="jsonl", per_file=300, max_files=1, max_tok=130000, lic="cc-by-4.0 (Nemotron-Agentic-v1)", max_bytes=600_000_000),
    CH("hermes_rt", "interstellarninja/hermes_reasoning_tool_use", r"data/train-.*\.parquet", "hermes_rt", {"calib": "tools", "gap": "tools-other"}, per_file=500, max_files=1, max_tok=20000, row_groups=True),
    CH("aya_coll", "CohereLabs/aya_collection_language_split", r"(arabic|czech|german|french|spanish|hindi|japanese|korean|russian|turkish|vietnamese|polish|indonesian|italian|portuguese|dutch|thai|ukrainian|swedish|hebrew|persian|greek|bengali|tamil|telugu)/train-.*\.parquet", "aya_coll", {"gap": "multilingual-chat", "calib": "multilingual"}, per_file=40, max_files=40, max_tok=8000, row_groups=True),
    CH("arena_en", "lmarena-ai/arena-human-preference-140k", r"data/train-.*\.parquet", "arena", {"calib": "chat", "gap": "long-chat"}, per_file=300, max_files=4, max_tok=30000, row_groups=True, english=True),
    CH("arena", "lmarena-ai/arena-human-preference-140k", r"data/train-.*\.parquet", "arena", {"gap": "multilingual-chat", "calib": "chat"}, per_file=400, max_files=7, max_tok=30000, row_groups=True),
    CH("nebius_swe", "nebius/SWE-agent-trajectories", r"data/train-.*\.parquet", "nebius_swe", {"gap": "agent-sessions", "calib": "agentic"}, per_file=45, max_files=5, max_tok=130000, row_groups=True),
    CH("ccbench", "zai-org/CC-Bench-trajectories", r"train\.parquet", "ccbench", {"gap": "agent-sessions", "calib": "agentic"}, per_file=400, max_files=1, max_tok=130000),
]))


# ------------------------------------------------------------------ file streaming
_FS = None
def fs():
    global _FS
    if _FS is None:
        from huggingface_hub import HfFileSystem
        _FS = HfFileSystem()
    return _FS


def listing(repo):
    """the repo's file list, cached in OUT/listing (one API call per repo, not per source: HPLT alone has 100,000 files and the Hub rate-limits)"""
    p = f"{OUT}/listing/{repo.replace('/', '__')}.json"
    if os.path.exists(p): return json.load(open(p))
    from huggingface_hub import HfApi
    fs_ = HfApi().list_repo_files(repo, repo_type="dataset"); os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(fs_, open(p + ".part", "w")); os.replace(p + ".part", p)
    return fs_


def list_files(repo, pat):
    rx = re.compile(pat)
    return sorted(f for f in listing(repo) if rx.fullmatch(f))


def open_lines(path, max_bytes):
    raw = fs().open(path, "rb")
    if path.endswith(".gz"): f = io.TextIOWrapper(gzip.GzipFile(fileobj=raw), encoding="utf-8", errors="replace")
    elif path.endswith(".xz"): f = io.TextIOWrapper(lzma.LZMAFile(raw), encoding="utf-8", errors="replace")
    else: f = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
    n = 0
    try:
        for l in f:
            n += len(l)
            if n > max_bytes: break
            if l.strip():
                try: yield json.loads(l)
                except Exception: continue
    finally: raw.close()


def open_parquet(path, rng, row_groups):
    import pyarrow.parquet as pq
    raw = fs().open(path, "rb"); pf = pq.ParquetFile(raw)
    order = list(range(pf.num_row_groups))
    if row_groups: rng.shuffle(order)
    try:
        for g in order:
            for r in pf.read_row_group(g).to_pylist(): yield r
    finally: raw.close()


def records(s, rng, full):
    """(file, record); a file is left as soon as `full` (a set) holds it"""
    repo = s["repo"]; files = list(s["files"]) if s.get("files") else list_files(repo, s["pat"])
    rng.shuffle(files); files = files[: s.get("max_files", 4)]
    for f in files:
        path = f"datasets/{repo}/{f}"
        try:
            it = open_parquet(path, rng, s.get("row_groups", False)) if s["reader"] == "parquet" else open_lines(path, s.get("max_bytes", 150_000_000))
            for r in it:
                yield f, r
                if f in full: break
        except Exception as e:
            print(f"  file {f}: {type(e).__name__} {str(e)[:160]}", flush=True)


def build_one(sid, cap, probe=False):
    s = SOURCES[sid]; rng = random.Random(f"{SEED}-{sid}"); ad = ADAPT[s["adapter"]]
    os.makedirs(f"{OUT}/cand", exist_ok=True); fn = f"{OUT}/cand/{sid}.jsonl"
    if os.path.exists(f"{OUT}/cand/{sid}.stats.json") and not probe: print(sid, "done already", flush=True); return
    st = collections.Counter(); per = collections.Counter(); full = set(); out = []; t0 = time.time()
    min_tok, max_tok = s.get("min_tok", 64), s.get("max_tok", 40000)
    for f, r in records(s, rng, full):
        st["records"] += 1
        try: res = ad(r, s)
        except Exception as e: st["adapter-error:" + type(e).__name__] += 1; continue
        if isinstance(res, tuple): st["adapt:" + res[1]] += 1; continue
        for d in res:
            if d["kind"] == "text":
                prompt = d["text"][:1_400_000]
                if has_special(prompt): st["special-token"] += 1; continue
            else:
                if has_special(json.dumps(d["msgs"], ensure_ascii=False)): st["special-token"] += 1; continue
                try: prompt, think = render_chat(d["msgs"], d["tools"])
                except Exception as e: st["render-error"] += 1; continue
                d["extra"]["thinking"] = think
                pc = tok().apply_chat_template(d["msgs"], tools=d["tools"] or None, tokenize=False)     # the challenge's / xcorp's rendering (default template: xhigh preamble)
                d["extra"]["prompt_calib"] = pc
            n = ntok(prompt)
            if n < min_tok: st["short"] += 1; continue
            if n > max_tok and not s.get("book"): st["long"] += 1; continue
            if d["kind"] == "text" and repetitive(prompt): st["repetitive"] += 1; continue
            per[f] += 1; st["accepted"] += 1
            if per[f] >= s.get("per_file", 100): full.add(f)
            out.append({"sid": sid, "set_use": s["set_use"], "source": s["repo"] + ("/" + s["lang"] if s.get("lang") else ""), "kind": d["kind"], "tokens": n, "prompt": prompt,
                        "lang": d.get("lang"), "lic": d.get("lic") or s.get("lic"), "extra": d["extra"], "file": f})
        if len(out) >= cap: break
        if probe and st["records"] >= 60: break
    if probe:
        print(sid, dict(st), "tokens", [o["tokens"] for o in out][:12], flush=True)
        for o in out[:1]: print("   ", o["kind"], o["lic"], repr(o["prompt"][:260]), flush=True)
        return out
    with open(fn + ".part", "w") as f:
        for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
    os.replace(fn + ".part", fn)
    stats = {"sid": sid, "repo": s["repo"], "set_use": s["set_use"], "docs": len(out), "tokens": sum(o["tokens"] for o in out), "counters": dict(st), "secs": round(time.time() - t0)}
    json.dump(stats, open(f"{OUT}/cand/{sid}.stats.json", "w"))
    print(sid, json.dumps(stats), flush=True)


def expand(pats):
    ids = []
    for p in pats:
        ids += list(SOURCES) if p == "ALL" else [k for k in SOURCES if k == p or (p.endswith("*") and k.startswith(p[:-1]))]
    return ids


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("sources", nargs="*"); ap.add_argument("--cap", type=int, default=600); ap.add_argument("--probe", action="store_true"); ap.add_argument("--list", action="store_true"); ap.add_argument("--listing", action="store_true")
    a = ap.parse_args()
    if a.list: print("\n".join(SOURCES)); sys.exit(0)
    if a.listing:
        for r in sorted(set(v["repo"] for v in SOURCES.values() if "files" not in v)): print(r, len(listing(r)), flush=True)
        sys.exit(0)
    for sid in expand(a.sources):
        try: build_one(sid, a.cap, a.probe)
        except Exception as e: print(sid, "FAILED", type(e).__name__, str(e)[:300], flush=True)
