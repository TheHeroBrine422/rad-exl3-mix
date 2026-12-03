import sys, json, numpy as np
sys.path.insert(0, "/data/q27/queue/code/tools/qad/qad214"); import cmp214
Q="/data/q27/queue"; S=f"{Q}/scores"
sets={"j217":(f"{Q}/../w217/slices/golden-j217", f"{S}/UN4.00.json.rows", f"{S}/FIN40-ckpt-raw-1.45e+07.json.rows"),
      "JX31":(f"{Q}/slices/golden-v31x", f"{S}/JX31-UN4.00.json.rows", f"{S}/JX31-FIN40-ckpt-1e+07.json.rows"),
      "JV31":(f"{Q}/slices/golden-v31ver", f"{S}/JV31-UN4.00.json.rows", f"{S}/JV31-FIN40-ckpt-1e+07.json.rows")}
for name,(g,a,b) in sets.items():
    import os
    g=os.path.realpath(g)
    xa,n=cmp214.doc_sums(g,a); xb,n2=cmp214.doc_sums(g,b); assert (n==n2).all()
    docs=json.load(open(f"{g}/kld.json"))["docs"]
    meta=[json.loads(l) for l in open(f"{g}/corpus.meta.jsonl")] if os.path.exists(f"{g}/corpus.meta.jsonl") else [{}]*len(docs)
    d=xb-xa; tot_a=xa.sum(); tot_b=xb.sum()
    print(f"== {name}: docs {len(n)} rows {n.sum()} mean unhealed {tot_a/n.sum():.5f} healed {tot_b/n.sum():.5f} ratio {tot_b/tot_a:.4f}")
    o=np.argsort(-d)
    print("   worst 10 by added KL (share of total healed-unhealed change in parentheses):")
    for i in o[:10]:
        m=meta[i] if i<len(meta) else {}
        src=docs[i].get("source") or m.get("source") or m.get("cell") or "?"
        print(f"   doc {i:4d} rows {n[i]:6d} unhealed {xa[i]/n[i]:.4f} healed {xb[i]/n[i]:.4f} x{xb[i]/max(xa[i],1e-12):.2f}  dKLsum {d[i]:+9.1f} ({d[i]/max(d.sum(),1e-9)*100:+6.0f}%)  {src} {m.get('cell','')} tok {docs[i].get('tokens')}")
    k=10; print(f"   without the worst {k}: ratio {(tot_b-d[o[:k]].sum())/(tot_a):.4f};  best 10 docs take {d[o[-10:]].sum():+.1f}, total change {d.sum():+.1f}")
