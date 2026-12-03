import sys, json, numpy as np, os
from tokenizers import Tokenizer
Q="/data/q27/queue"; S=f"{Q}/scores"
tok=Tokenizer.from_file(sys.argv[1])
cases=[("j217",os.path.realpath(f"{Q}/../w217/slices/golden-j217"),"UN4.00","FIN40-ckpt-raw-1.45e+07",66),
       ("JX31",f"{Q}/slices/golden-v31x","JX31-UN4.00","JX31-FIN40-ckpt-1e+07",13),
       ("JX31",f"{Q}/slices/golden-v31x","JX31-UN4.00","JX31-FIN40-ckpt-1e+07",79)]
for name,g,a,b,di in cases:
    m=json.load(open(f"{g}/kld.json")); d=m["docs"][di]; gen=np.fromfile(f"{g}/gen.u8",np.uint8).astype(bool)
    toks=np.fromfile(f"{g}/tokens.i32",np.int32)
    sl=slice(d["row0"], d["row0"]+d["tokens"]-1-d["score_from"])
    A=np.fromfile(f"{S}/{a}.json.rows",np.float32).reshape(-1,4)[sl,0]; B=np.fromfile(f"{S}/{b}.json.rows",np.float32).reshape(-1,4)[sl,0]; G=gen[sl]
    dd=(B-A)*G; o=np.argsort(-dd)
    print(f"== {name} doc {di} src {d.get('source')} gen rows {G.sum()} sumΔ {dd.sum():.1f}; top-5 positions carry {dd[o[:5]].sum():.1f}, top-20 {dd[o[:20]].sum():.1f}")
    # token offset: rows index positions predicting token at row+1? print context around top positions
    t0=d.get("orig",0)
    for p in o[:5]:
        # global token index ~ doc token start + score_from + p + 1 (predicted token)
        tstart=int(m["docs"][di].get("tok0", -1)) if "tok0" in m["docs"][di] else None
        print(f"   pos {p}: unhealed {A[p]:.3f} healed {B[p]:.3f}")
    # where in the doc are the spikes (fraction)
    print("   spike positions (frac of doc):", [round(p/len(A),2) for p in o[:10]])
