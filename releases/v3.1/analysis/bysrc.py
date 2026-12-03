import sys, json, numpy as np, os, collections
sys.path.insert(0, "/data/q27/queue/code/tools/qad/qad214"); import cmp214
Q="/data/q27/queue"; S=f"{Q}/scores"
for SZ,A in (("3.50","FIN35"),("4.00","FIN40")):
  for name,g,un,he in (("JX31",f"{Q}/slices/golden-v31x",f"JX31-UN{SZ}",f"JX31-{A}-ckpt-1e+07"),("JV31",f"{Q}/slices/golden-v31ver",f"JV31-UN{SZ}",f"JV31-{A}-ckpt-1e+07")):
    xa,n=cmp214.doc_sums(g,f"{S}/{un}.json.rows"); xb,_=cmp214.doc_sums(g,f"{S}/{he}.json.rows")
    docs=json.load(open(f"{g}/kld.json"))["docs"]
    meta=[json.loads(l) for l in open(f"{g}/corpus.meta.jsonl")] if os.path.exists(f"{g}/corpus.meta.jsonl") else None
    agg=collections.defaultdict(lambda:[0.,0.,0,0,0])
    for i,d in enumerate(docs):
        k=(meta[i].get("cell") if meta else None) or d.get("source"); a=agg[k]; a[0]+=xa[i]; a[1]+=xb[i]; a[2]+=1; a[3]+=int(xb[i]>xa[i]); a[4]+=n[i]
    print(f"== {SZ} {name}")
    for k,(a,b,c,w,r) in sorted(agg.items(), key=lambda x:-x[1][0])[:9]:
        print(f"   {str(k)[:28]:28s} docs {c:3d} rows {r:7d} ratio {b/a:.3f}  worse {w}/{c}")
