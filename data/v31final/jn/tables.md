
## JN-calib: 349 documents, 821,304 tokens, 660,831 scored rows (max doc 103,789 tokens)

| category | docs | tokens | scored rows | median doc tokens |
|---|---|---|---|---|
| long | 1 | 103,789 | 103,788 | 103,789 |
| web | 56 | 77,345 | 77,289 | 696 |
| reasoning | 11 | 76,372 | 75,020 | 2,734 |
| code | 70 | 68,112 | 68,042 | 378 |
| science | 7 | 61,877 | 61,870 | 6,863 |
| agentic | 4 | 174,628 | 52,931 | 36,911 |
| chat | 29 | 53,850 | 41,472 | 1,230 |
| multilingual | 35 | 36,245 | 36,210 | 523 |
| books | 12 | 35,015 | 35,003 | 2,441 |
| math | 20 | 29,623 | 29,603 | 1,321 |
| encyclopedic | 25 | 22,654 | 22,629 | 676 |
| qa | 34 | 22,030 | 21,996 | 417 |
| tools | 40 | 44,376 | 19,595 | 841 |
| legal | 5 | 15,388 | 15,383 | 2,578 |

| source (HF repo) | docs | tokens | licence(s) in the records |
|---|---|---|---|
| bigcode/commitpackft | 57 | 20,206 | mit (29); apache-2.0 (15); bsd-3-clause (10); bsd-2-clause (3) |
| HPLT/HPLT2.0_cleaned | 33 | 32,540 | cc0-1.0 (HPLT 2.0 cleaned; no claim of ownership of the crawled text) (33) |
| interstellarninja/hermes_reasoning_tool_use | 31 | 28,308 | apache-2.0 (hermes_reasoning_tool_use; xlam-derived prompts, see its card) (31) |
| lmarena-ai/arena-human-preference-140k | 20 | 40,263 | cc-by-4.0 (arena-human-preference-140k) (20) |
| open-web-math/open-web-math | 20 | 29,623 | odc-by (OpenWebMath; CommonCrawl ToU) (20) |
| common-pile/cccc_filtered | 19 | 32,932 | Creative Commons pages (Common Pile cccc_filtered) (19) |
| allenai/c4 | 19 | 25,956 | odc-by (C4) (19) |
| common-pile/news_filtered | 18 | 18,457 | Creative Commons - Attribution (18) |
| common-pile/foodista_filtered | 13 | 9,704 | Creative Commons - Attribution (13) |
| common-pile/wikiteam_filtered | 12 | 12,950 | Creative Commons - Attribution Share-Alike (12) |
| common-pile/github_archive_filtered | 12 | 7,461 | MIT (6); Apache-2.0 (4); apache-2.0 (1); mit (1) |
| nvidia/Nemotron-Post-Training-Dataset-v1 | 11 | 76,372 | cc-by-4.0 (Nemotron-Post-Training-Dataset-v1) (11) |
| common-pile/ubuntu_irc_filtered | 11 | 8,008 | Public Domain (11) |
| AI-MO/NuminaMath-1.5 | 11 | 6,561 | apache-2.0 (NuminaMath-1.5) (11) |
| wikimedia/wikisource | 10 | 29,755 | cc-by-sa-3.0 / gfdl (10) |
| nvidia/Nemotron-Agentic-v1 | 9 | 16,068 | cc-by-4.0 (Nemotron-Agentic-v1) (9) |
| HuggingFaceH4/ultrachat_200k | 9 | 13,587 | mit (UltraChat 200k) (9) |
| codeparrot/github-code-clean | 5 | 25,843 | apache-2.0 (2); mit (2); bsd-3-clause (1) |
| common-pile/stackv2_html_filtered | 4 | 17,459 | MIT (2); BSD-2-Clause (1); Apache-2.0 (1) |
| Fsoft-AIC/the-vault-function | 4 | 4,604 | mit (the-vault; repo licences permissive) (4) |
| HuggingFaceFW/finepdfs-edu | 3 | 31,617 | odc-by (FinePDFs-edu; CommonCrawl ToU) (3) |
| common-pile/oercommons_filtered | 3 | 23,397 | Public Domain (3) |
| common-pile/usgpo_filtered | 2 | 110,185 | Public Domain (2) |
| zai-org/CC-Bench-trajectories | 2 | 108,733 | mit (CC-Bench-trajectories) (2) |
| nebius/SWE-agent-trajectories | 2 | 65,895 | cc-by-4.0 (nebius/SWE-agent-trajectories) (2) |
| common-pile/youtube_filtered | 2 | 3,705 | Creative Commons - Attribution (2) |
| joelniklaus/eurlex_resources | 2 | 3,192 | cc-by-4.0 (EUR-Lex via eurlex_resources) (2) |
| common-pile/pressbooks_filtered | 1 | 6,863 | Creative Commons - Attribution (1) |
| common-pile/uspto_filtered | 1 | 5,021 | Creative Commons - Attribution (1) |
| common-pile/library_of_congress_filtered | 1 | 3,566 | Public Domain (1) |
| common-pile/pre_1929_books_filtered | 1 | 1,694 | Public Domain (1) |
| common-pile/regulations_filtered | 1 | 779 | Public Domain (1) |

dedup (13-gram windows, sampled 1/4; text: every window, chat: windows ending in scored tokens): external overlap with calib + public + xcorp + xgap: max 0.284, 99th pct 0.174, mean 0.0066, 70 docs with any non-boilerplate hit, 10 with >= 5 %; internal (vs documents accepted earlier in the three sets): max 0.182.

## JN-gap: 356 documents, 1,050,424 tokens, 704,001 scored rows (max doc 46,671 tokens)

| category | docs | tokens | scored rows | median doc tokens |
|---|---|---|---|---|
| long-docs | 8 | 213,304 | 213,296 | 23,780 |
| multilingual-text | 135 | 139,227 | 139,092 | 712 |
| agent-sessions | 34 | 411,292 | 105,838 | 7,017 |
| multilingual-chat | 109 | 96,941 | 83,308 | 280 |
| code-langs | 37 | 70,454 | 70,417 | 1,426 |
| long-chat | 9 | 57,692 | 56,135 | 4,744 |
| tools-other | 24 | 61,514 | 35,915 | 2,210 |

| source (HF repo) | docs | tokens | licence(s) in the records |
|---|---|---|---|
| HPLT/HPLT2.0_cleaned | 133 | 134,472 | cc0-1.0 (HPLT 2.0 cleaned; no claim of ownership of the crawled text) (133) |
| lmarena-ai/arena-human-preference-140k | 58 | 100,992 | cc-by-4.0 (arena-human-preference-140k) (58) |
| CohereLabs/aya_collection_language_split | 53 | 9,511 | apache-2.0 (aya_collection_language_split) (53) |
| codeparrot/github-code-clean | 32 | 66,805 | apache-2.0 (22); mit (6); unlicense (4) |
| nvidia/Nemotron-Agentic-v1 | 22 | 83,434 | cc-by-4.0 (Nemotron-Agentic-v1) (22) |
| zai-org/CC-Bench-trajectories | 12 | 215,180 | mit (CC-Bench-trajectories) (12) |
| nebius/SWE-agent-trajectories | 12 | 158,873 | cc-by-4.0 (nebius/SWE-agent-trajectories) (12) |
| interstellarninja/hermes_reasoning_tool_use | 12 | 15,319 | apache-2.0 (hermes_reasoning_tool_use; xlam-derived prompts, see its card) (12) |
| nvidia/Nemotron-Post-Training-Dataset-v1 | 5 | 37,346 | cc-by-4.0 (Nemotron-Post-Training-Dataset-v1) (5) |
| bigcode/commitpackft | 5 | 3,649 | mit (3); bsd-3-clause (1); apache-2.0 (1) |
| wikimedia/wikisource | 4 | 148,582 | cc-by-sa-3.0 / gfdl (4) |
| common-pile/youtube_filtered | 2 | 4,755 | Creative Commons - Attribution (2) |
| HuggingFaceH4/ultrachat_200k | 2 | 6,784 | mit (UltraChat 200k) (2) |
| common-pile/usgpo_filtered | 1 | 18,226 | Public Domain (1) |
| common-pile/oercommons_filtered | 1 | 17,712 | Public Domain (1) |
| common-pile/wikiteam_filtered | 1 | 15,758 | Creative Commons - Attribution Share-Alike (1) |
| joelniklaus/eurlex_resources | 1 | 13,026 | cc-by-4.0 (EUR-Lex via eurlex_resources) (1) |

dedup (13-gram windows, sampled 1/4; text: every window, chat: windows ending in scored tokens): external overlap with calib + public + xcorp + xgap: max 0.254, 99th pct 0.071, mean 0.0050, 82 docs with any non-boilerplate hit, 10 with >= 5 %; internal (vs documents accepted earlier in the three sets): max 0.292.

## JN-ood: 305 documents, 1,322,741 tokens, 1,322,436 scored rows (max doc 196,438 tokens)

| category | docs | tokens | scored rows | median doc tokens |
|---|---|---|---|---|
| verylong | 5 | 848,301 | 848,296 | 176,790 |
| legal-patent | 50 | 210,339 | 210,289 | 2,438 |
| literary | 50 | 91,416 | 91,366 | 890 |
| lowres | 50 | 79,104 | 79,054 | 1,355 |
| math-latex | 50 | 40,683 | 40,633 | 305 |
| structured | 50 | 33,527 | 33,477 | 321 |
| rare-code | 50 | 19,371 | 19,321 | 357 |

| source (HF repo) | docs | tokens | licence(s) in the records |
|---|---|---|---|
| bigcode/commitpackft | 106 | 36,511 | mit (58); apache-2.0 (26); bsd-3-clause (15); unlicense (2) |
| wikimedia/wikisource | 50 | 91,416 | cc-by-sa-3.0 / gfdl (50) |
| HPLT/HPLT2.0_cleaned | 50 | 79,104 | cc0-1.0 (HPLT 2.0 cleaned; no claim of ownership of the crawled text) (50) |
| AI-MO/NuminaMath-1.5 | 13 | 5,917 | apache-2.0 (NuminaMath-1.5) (13) |
| common-pile/arxiv_abstracts_filtered | 13 | 3,755 | Creative Commons Zero - Public Domain (13) |
| common-pile/usgpo_filtered | 12 | 350,434 | Public Domain (12) |
| open-web-math/open-web-math | 12 | 27,723 | odc-by (OpenWebMath; CommonCrawl ToU) (12) |
| common-pile/uk_hansard_filtered | 11 | 68,156 | Open Parliament Licence (11) |
| common-pile/uspto_filtered | 11 | 74,398 | Creative Commons - Attribution (11) |
| joelniklaus/eurlex_resources | 9 | 17,355 | cc-by-4.0 (EUR-Lex via eurlex_resources) (9) |
| common-pile/regulations_filtered | 9 | 14,139 | Public Domain (9) |
| common-pile/ubuntu_irc_filtered | 3 | 18,281 | Public Domain (3) |
| common-pile/stackv2_html_filtered | 3 | 1,394 | MIT (3) |
| common-pile/pre_1929_books_filtered | 2 | 337,720 | Public Domain (2) |
| common-pile/library_of_congress_filtered | 1 | 196,438 | Public Domain (1) |

dedup (13-gram windows, sampled 1/4; text: every window, chat: windows ending in scored tokens): external overlap with calib + public + xcorp + xgap: max 0.078, 99th pct 0.041, mean 0.0015, 26 docs with any non-boilerplate hit, 2 with >= 5 %; internal (vs documents accepted earlier in the three sets): max 0.090.
