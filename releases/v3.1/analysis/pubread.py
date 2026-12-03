import sys, os, json
sys.path.insert(0, "/data/q27/queue/code/tools/qad/qad214"); import cmp214
G="/data/q27/challenge/golden/public"; P="/data/q27/v31rel/public"; S="/data/q27/queue/scores"
print("public corpus (596 docs, scored rows), V3.1 / V3 paired per-doc")
for var in ("host-emb","vram"):
    for sz in ("2.00","2.50","3.00","3.50","4.00"):
        a=f"{P}/v3-{var}-{sz}.json.rows"; b=f"{P}/v31-{var}-{sz}.json.rows"
        if not (os.path.exists(a) and os.path.exists(b)): print(var, sz, "pending"); continue
        xa,n=cmp214.doc_sums(G,a); xb,_=cmp214.doc_sums(G,b); r=cmp214.paired(xa,xb,n)
        print(f"{var:8s} {sz}  V3 {xa.sum()/n.sum():.5f}  V3.1 {xb.sum()/n.sum():.5f}  ratio {r['ratio']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]  better/worse {r['docs_better']}/{r['docs_worse']}")
# vram vs host-emb gaps on JV31 / JX31
for st,g in (("JV31","/data/q27/queue/slices/golden-v31ver"),("JX31","/data/q27/queue/slices/golden-v31x")):
    for sz,fin in (("2.00","FIN20"),("2.50","FIN25"),("3.00","FIN30"),("3.50","FIN35"),("4.00","FIN40")):
        f=[f"{S}/{st}-UN{sz}.json.rows",f"{S}/{st}-{fin}-ckpt-1e+07.json.rows",f"{S}/{st}-VR3-{sz}.json.rows",f"{S}/{st}-VR31-{sz}.json.rows"]
        if not all(os.path.exists(x) for x in f): print(st,sz,"pending"); continue
        v=[cmp214.doc_sums(g,x) for x in f]; n=v[0][1]; m=[x[0].sum()/n.sum() for x in v]
        r=cmp214.paired(v[2][0],v[3][0],n)
        print(f"{st} {sz} host-emb V3 {m[0]:.5f} V3.1 {m[1]:.5f} | vram V3 {m[2]:.5f} V3.1 {m[3]:.5f} ratio {r['ratio']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | vram/host V3 {m[2]/m[0]:.3f} V3.1 {m[3]/m[1]:.3f}")
