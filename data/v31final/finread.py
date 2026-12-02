import sys, json, numpy as np
sys.path.insert(0, "/data/q27/queue/code/v3/qad214"); import cmp214
Q="/data/q27/queue"
import sys as _s
A,SZ=_s.argv[1],_s.argv[2]
for s, g in (("JV31","golden-v31ver"),("JT31","golden-v31tr"),("JX31","golden-v31x")):
    gd=f"{Q}/slices/{g}"
    import os
    if not os.path.exists(f"{Q}/scores/{s}-UN{SZ}.json.rows"): print(s,"pending"); continue
    xc,n=cmp214.doc_sums(gd,f"{Q}/scores/{s}-UN{SZ}.json.rows"); x,n2=cmp214.doc_sums(gd,f"{Q}/scores/{s}-{A}-ckpt-1e+07.json.rows"); assert (n==n2).all()
    r=cmp214.paired(xc,x,n)
    print(s, "unhealed %.5f"%(xc.sum()/n.sum()), A+" %.5f"%(x.sum()/n.sum()), "ratio %.4f [%.4f, %.4f]"%(r["ratio"],*r["ci95"]), "docs better/worse", r["docs_better"], r["docs_worse"])
