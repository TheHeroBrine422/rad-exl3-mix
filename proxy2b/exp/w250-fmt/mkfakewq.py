#!/usr/bin/env python3
"""mkfakewq.py MODEL OUT [bits] -- smoke-test stand-in for ourq --save-wq: every trunk linear RTN-quantized per row to
`bits` (uniform grid, per-row absmax scale), written as OUT/<hf key>.safetensors {weight f16 [out, in]}"""
import os, sys, torch
from safetensors import safe_open
from safetensors.torch import save_file
model, out = sys.argv[1:3]; bits = int(sys.argv[3]) if len(sys.argv) > 3 else 3
os.makedirs(out, exist_ok=True); n = 0
for f in sorted(os.listdir(model)):
    if not f.endswith(".safetensors"): continue
    with safe_open(os.path.join(model, f), "pt") as h:
        for k in h.keys():
            if ".language_model.layers." not in k or not k.endswith(".weight"): continue
            if not k.endswith(("in_proj_qkv.weight", "in_proj_z.weight", "out_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight", "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight")): continue
            w = h.get_tensor(k).float(); q = 2 ** (bits - 1) - 1
            s = w.abs().amax(1, keepdim=True) / q
            wq = (torch.round(w / s).clamp(-q, q) * s).half()
            save_file({"weight": wq}, os.path.join(out, k[:-len(".weight")] + ".safetensors")); n += 1
print(n, "tensors")
