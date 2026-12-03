import sys, numpy as np
sys.path.insert(0, "/tmp/erniechk-scripts")
import cmp as C
for L, e, w in [(1, 0, "w1"), (5, 7, "w1"), (20, 311, "w2"), (42, 500, "w3")]:
    nm = f"model.layers.{L}.block_sparse_moe.experts.{e}.{w}"
    _, sh, b = C.get(C.R4, nm + ".weight", C.IDX, C.CACHE); p = np.frombuffer(b, np.uint8)
    codes = np.concatenate([p & 15, p >> 4]); codes = np.where(codes == 8, 0, codes)  # -0 == +0
    c = np.bincount(codes, minlength=16) / codes.size; c = c[c > 0]
    mag = np.bincount(codes & 7, minlength=8) / codes.size
    print(f"L{L} e{e} {w}: code entropy {-(c*np.log2(c)).sum():.3f} bits (+0.25 scale = {-(c*np.log2(c)).sum()+0.25:.2f} bpw); magnitude use", np.round(mag, 3))
