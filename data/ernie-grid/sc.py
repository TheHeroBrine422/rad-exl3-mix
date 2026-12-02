import sys, numpy as np
sys.path.insert(0, "/tmp/erniechk-scripts")
from cmp import *
nm = "model.layers.5.self_attn.linear_q_down_proj"
_, ssh, sc = get(R8, nm + ".weight_scale_inv", IDX, CACHE); s = np.frombuffer(sc, np.float32).reshape(ssh)
b = bf(nm); am = np.array([[np.abs(b[i:i+128, j:j+128]).max() for j in range(0, b.shape[1], 128)] for i in range(0, b.shape[0], 128)])
print("scale/(amax/448) quantiles:", np.quantile(s / (am / 448), [0, .1, .5, .9, 1]))
print("scales power of two:", np.mean(np.log2(s) == np.round(np.log2(s))))
f8 = fp8blk(R8, nm); _, sh, w = get(R8, nm + ".weight", IDX, CACHE); q = e4m3(w).reshape(sh)
print("max |fp8 code| per block quantiles:", np.quantile([np.abs(q[i:i+128, j:j+128]).max() for i in range(0, 1024, 128) for j in range(0, 4096, 128)], [0, .5, 1]))
# is bf16 within half an fp8 step of fp8repo? (i.e. fp8 = round(bf16/s) with this s)
r = e4m3_round(b / np.repeat(np.repeat(s, 128, 0), 128, 1))
print("round(bf16/s_repo) == repo codes:", np.mean(r == q))
S = np.repeat(np.repeat(s, 128, 0), 128, 1); x = b / S; mm = r != q
i = np.searchsorted(_tab := np.unique(e4m3(np.arange(256, dtype=np.uint8).tobytes())[~np.isnan(e4m3(np.arange(256, dtype=np.uint8).tobytes()))]), q[mm])
j = np.searchsorted(_tab, r[mm]); print("mismatch code-step distance:", np.unique(np.abs(i - j), return_counts=True))
lo = np.minimum(q[mm], r[mm]); hi = np.maximum(q[mm], r[mm]); pos = (x[mm] - lo) / (hi - lo)
print("position of bf16 between the two codes (0.5 = midpoint) quantiles:", np.quantile(pos, [0, .05, .5, .95, 1]))
