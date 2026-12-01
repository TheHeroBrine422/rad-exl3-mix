#!/usr/bin/env python3
"""Write texts.json: the fixed harrier-oss-v1 test set (w248).

Short and long texts, code, multilingual, with and without the models' instruction prompts, plus a
tiny retrieval set (queries with `web_search_query`, documents bare). The two long texts are
public Apache-2.0 files from the radiance tree (its LICENSE and arch/qwen3_embed/qwen3_embed.cpp at
v2.4.1), so the set has no private data.

    gen_texts.py <radiance checkout at v2.4.1> > texts.json
"""
import json
import sys

R = sys.argv[1]
lic = open(f"{R}/LICENSE", encoding="utf-8").read()
code = open(f"{R}/arch/qwen3_embed/qwen3_embed.cpp", encoding="utf-8").read()

texts = []


def add(tid, text, prompt=None, role="misc"):
    texts.append({"id": tid, "text": text, "prompt_name": prompt, "role": role})


# short, bare
add("short-en", "The quick brown fox jumps over the lazy dog.")
add("short-1word", "hello")
add("short-q", "how do I reverse a linked list in place?")
add("short-num", "3.14159 2.71828 1.41421 1.73205")
add("short-emoji", "Deployment went fine 🎉 but the logs say ⚠️ disk at 91%.")
# multilingual
add("zh", "量子计算利用量子比特的叠加和纠缠来执行某些计算任务，速度可能远超经典计算机。")
add("ja", "東京は日本の首都であり、世界で最も人口の多い都市圏の一つです。")
add("ko", "서울은 대한민국의 수도이며 한강을 중심으로 발전한 도시입니다.")
add("de", "Die Bundesregierung hat beschlossen, den Ausbau erneuerbarer Energien deutlich zu beschleunigen.")
add("fr", "La tour Eiffel a été construite pour l'Exposition universelle de 1889 à Paris.")
add("es", "El aprendizaje automático permite a las computadoras aprender a partir de datos sin ser programadas explícitamente.")
add("ru", "Москва — столица России и крупнейший по численности населения город страны.")
add("ar", "القاهرة هي عاصمة مصر وأكبر مدينة في العالم العربي.")
add("hi", "भारत दुनिया का सबसे बड़ा लोकतंत्र है और इसकी राजधानी नई दिल्ली है।")
add("mixed", "The function `计算总和` returns la somme of all элементы in the list.")
# code
add("py", "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n")
add("c", "static int cmp(const void* a, const void* b) {\n    return *(const int*)a - *(const int*)b;\n}\n")
add("sql", "SELECT user_id, COUNT(*) AS n FROM orders WHERE created_at > NOW() - INTERVAL '7 days' GROUP BY user_id ORDER BY n DESC LIMIT 10;")
add("rust", "fn main() {\n    let v: Vec<u32> = (1..=10).filter(|x| x % 2 == 0).collect();\n    println!(\"{:?}\", v);\n}\n")
# medium (a few hundred tokens)
para = ("Embedding models map text to vectors so that semantically similar passages land close "
        "together. A retrieval system embeds a corpus once, stores the vectors in an index, and at "
        "query time embeds the question and returns the nearest documents by cosine similarity. ")
add("medium-en", para * 6)
add("medium-code", code[:3000])
# long (a few thousand tokens)
add("long-license", lic)
add("long-code", code)
# the same texts under prompts
add("p-web-short", "how do I reverse a linked list in place?", "web_search_query")
add("p-sts-en", "The quick brown fox jumps over the lazy dog.", "sts_query")
add("p-bitext-de", "Die Bundesregierung hat beschlossen, den Ausbau erneuerbarer Energien deutlich zu beschleunigen.", "bitext_query")
add("p-web-zh", "量子计算机的原理是什么？", "web_search_query")
add("p-sts-medium", para * 3, "sts_query")
# retrieval: query i's relevant document is doc i
qd = [
    ("what is the capital of france", "Paris is the capital and largest city of France, on the Seine."),
    ("how do vaccines train the immune system",
     "Vaccines expose the immune system to a harmless antigen so it builds memory cells and antibodies."),
    ("python sort list of dicts by key",
     "Use sorted(items, key=lambda d: d['name']) to order a list of dictionaries by one field."),
    ("why is the sky blue",
     "Rayleigh scattering makes short blue wavelengths scatter more in the atmosphere than red ones."),
    ("best way to store passwords in a database",
     "Store a salted hash made with a slow function such as bcrypt, scrypt or Argon2, never the plain text."),
    ("photosynthesis inputs and outputs",
     "Plants turn carbon dioxide and water into glucose and oxygen using light energy in chloroplasts."),
    ("如何学习一门新的编程语言", "学习编程语言最好的方法是边写小项目边阅读官方文档，并经常练习。"),
    ("Wann wurde die Berliner Mauer gebaut?", "Die Berliner Mauer wurde im August 1961 errichtet und fiel im November 1989."),
]
for i, (q, d) in enumerate(qd):
    add(f"rq{i}", q, "web_search_query", "query")
    add(f"rd{i}", d, None, "doc")

json.dump(texts, sys.stdout, ensure_ascii=False, indent=1)
print()
