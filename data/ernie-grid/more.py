import sys, numpy as np
sys.path.insert(0, "/tmp/erniechk-scripts")
import cmp as C
for L, e, w in [(1, 0, "w1"), (20, 311, "w2"), (42, 500, "w3")]:
    ex = f"model.layers.{L}.block_sparse_moe.experts.{e}.{w}"
    try: b = C.bf(ex); m4 = C.mxfp4(ex, True)
    except KeyError as k: print(ex, "missing", k); continue
    C.rep(f"L{L} e{e} {w} rtn_mx(bf16)==mxfp4", C.rtn_mx(b, "ceil"), m4)
