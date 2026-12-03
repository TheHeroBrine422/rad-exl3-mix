#!/usr/bin/env python3
"""mkhp.py CALIB MOM OUT --rho R --mode noise|damp -- #137 (RULES.md): partial activation denoising as a metric-only
change, H' = H + rho N, and its equal-trace damping control, as an ourq.py --hin dir (challenge layout).

  noise  H' = H + rho * N                         N = E[eta eta^T], eta = group input in the quantized model - bf16
                                                  (moments.py --mode quant: MOM/<group>.safetensors "N", sum over n)
  damp   H' = H + c * diag(H),  c = rho tr N / tr H   the same added trace, structureless (extra damping)

H is the calib input Hessian CALIB/<group>.safetensors (hessian_upper = sum over `rows` tokens, metadata k / rows);
N is rescaled to the same token count (N / n * rows). The sum is formed in fp64 from the stored f32 upper triangle and
written back as f32 with CALIB's metadata (plus "source"), so at rho = 0 the file is CALIB's byte for byte (gate G0).
Every trunk group of MOM is written (lm_head is not: ourq falls back to CALIB for groups without a file).
OUT/stats.jsonl per group: tr N / tr H (per token), the added trace share rho tr N / tr H, c (damp), hsub (the moment
pass's own clean H against calib's, a check that the hooks saw the right tensors)."""
import argparse, glob, json, os, struct
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("calib"); ap.add_argument("mom"); ap.add_argument("out")
ap.add_argument("--rho", type=float, required=True); ap.add_argument("--mode", choices=("noise", "damp"), required=True)
a = ap.parse_args()

def meta_of(p):
    with open(p, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; return json.loads(fh.read(n))["__metadata__"]

os.makedirs(a.out, exist_ok=True)
files = sorted(glob.glob(f"{a.mom}/*.input.safetensors"))
assert files, f"no moment files in {a.mom}"
st = open(f"{a.out}/stats.jsonl.part", "w")
for mf in files:
    g = os.path.basename(mf)[:-len(".safetensors")]
    cp = f"{a.calib}/{g}.safetensors"; meta = meta_of(cp); k, rows = int(meta["k"]), int(meta["rows"])
    with safe_open(cp, "pt", device="cpu") as f: up32 = f.get_tensor("hessian_upper")
    with safe_open(mf, "pt", device="cpu") as f:
        n = int(f.metadata()["n"]); N = f.get_tensor("N").double() / n; Hs = f.get_tensor("H").double() / n
    N = (N + N.T) / 2
    iu = torch.triu_indices(k, k); diag = iu[0] == iu[1]
    up = up32.double()
    trH = float(up[diag].sum()) / rows; trN = float(N.trace())
    Hm = torch.zeros(k, k, dtype=torch.float64); Hm[iu[0], iu[1]] = up / rows; Hm = Hm + Hm.triu(1).T
    hsub = float((Hs - Hm).norm() / Hm.norm())
    c = a.rho * trN / trH
    if a.mode == "noise": add = N[iu[0], iu[1]] * (a.rho * rows)
    else: add = torch.where(diag, up * c, torch.zeros_like(up))
    out = (up + add).float().contiguous()
    if a.rho == 0: assert torch.equal(out, up32), g
    p = f"{a.out}/{g}.safetensors"
    save_file({"hessian_upper": out}, p + ".part", metadata=dict(meta, source=f"mkhp {a.mode} rho {a.rho} from {a.mom}"))
    os.replace(p + ".part", p)
    r = {"group": g, "mode": a.mode, "rho": a.rho, "n": n, "rows": rows, "k": k, "trN_trH": trN / trH,
         "added_share": a.rho * trN / trH, "c": c if a.mode == "damp" else None, "hsub_vs_calib": hsub}
    st.write(json.dumps(r) + "\n")
    print(f"{g:60s} trN/trH {trN / trH:.4e} added {a.rho * trN / trH:.4e} hsub {hsub:.3f}", flush=True)
st.close(); os.replace(f"{a.out}/stats.jsonl.part", f"{a.out}/stats.jsonl")
print(f"MKHP DONE {len(files)} groups -> {a.out}")
