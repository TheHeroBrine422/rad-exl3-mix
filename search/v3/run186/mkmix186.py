#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkmix186.py SRC_PICK.mix OUTDIR ARM... -- #186's arms as radmix mixfiles, one change from the 2.5 pick each.

Arms (the pick = ref183-init-2.5.mix, base = base-T4.rad; every other line is copied unchanged):
  pick      the pick itself (copy)
  E-t2875   token_embd: trellis K1.625 -> trellis K2.875 (emb-t-i8-K2.875.rad)
  E-bf16    token_embd: trellis K1.625 -> plain bf16 (emb-bf16.rad); census expects 'plain - bf16'
  H-u4      output.weight: hd-u2.875 -> hd-u4
  A-bf16ab  the 48 GDN layers' a/b: fused trellis ssm_ab (K4, from base-T4) -> plain ssm_a / ssm_b (bf16, from
            emb-bf16.rad). base-T4 has no plain a/b (its build dropped them), so each layer gets
            `drop ssm_ab` + `add ssm_a` + `add ssm_b` (donor emb-bf16.rad, plain bf16 copies, 48 layers each)
  L0-K2.5   layers 0-7, every trunk trellis tensor -> K2.5 pack
  L8-K2.5   layers 8-15, every trunk trellis tensor -> K2.5 pack
  ATT-K2.5  all attention tensors (attn_qg / attn_k / attn_v / attn_output, 16 layers) -> K2.5 pack
  GDN-K2.5  all GDN ssm_qkv / ssm_z tensors (48 layers x 2) -> K2.5 pack
Round 2 (arms2): the attention, early-FFN and early-ssm_out narrowing of the round-1 winner (ATT-K2.5)."""
import os, re, sys

PACK = "/data/q27/packs-mad/q27v3-635bac02-k{k}-mad-s6c57a3d1.rad"
EMB_T = "/data/q27/emb/trellis/emb-t-i8-K{k}.rad"
EMB_BF16 = "/data/q27/emb/emb-bf16.rad"
HEAD = "/data/q27/w158/heads/hd-u{k}.rad"
TRUNK = re.compile(r"^blk\.(\d+)\.(\w+)\.weight (\S+)$")
ATT = {"attn_qg", "attn_k", "attn_v", "attn_output"}
GDN = {"ssm_qkv", "ssm_z"}


ATT_T = ("attn_qg", "attn_k", "attn_v", "attn_output")


def arms2(lines):
    """round 2 (narrowing the round-1 winner; the 2.5 pick with one group of trunk tensors -> K2.5 each):
    ATT-early      all four attention tensors of layers 3 and 7 (the two early attention layers, K1-2.1 in the pick)
    ATT-late       all attention tensors of layers 11..63 (the complement of ATT-early)
    ATT-19+        all attention tensors of layers 19..63 (ATT-late without layers 11 and 15; added after round 2:
                   L8-K2.5 covers layers 11 and 15 and does not move doc 100, so the ATT-late effect must sit in 19..63)
    ATT-19+-down   the layers 19..63 attention tensors the pick gives K above 2.5 (36 of 48) -> K2.5; the rest as pick
    ATT-19+-up     the layers 19..63 attention tensors the pick gives K below 2.5 (8 of 48) -> K2.5; the rest as pick
    ATTout-early   attn_output of layers 3, 7, 11, 15 (the pick's lowest attention K: 1.0 / 1.125 / 1.375 / 1.625)
    ATTnoout-early attn_qg / attn_k / attn_v of layers 3, 7, 11, 15 (the same layers without the output projection)
    ATT-L3         all four attention tensors of layer 3 only
    ATT-L7         all four attention tensors of layer 7 only
    FFN-early      ffn_gate_up and ffn_down of layers 0..7
    SSMout-early   ssm_out of the GDN layers 0..7 (K1.125-1.875 in the pick)"""
    def retarget_k(keep):
        """like retarget, but keep(layer, type, pick K) decides; K is read from the pick's pack name"""
        out = []
        for l in lines:
            m = TRUNK.match(l)
            if m and keep(int(m.group(1)), m.group(2), float(re.search(r"-k([0-9.]+)-mad", m.group(3)).group(1))):
                out.append(f"blk.{m.group(1)}.{m.group(2)}.weight {PACK.format(k='2.5')}")
            else:
                out.append(l)
        return out

    def retarget(keep):
        out = []
        for l in lines:
            m = TRUNK.match(l)
            if m and keep(int(m.group(1)), m.group(2)):
                out.append(f"blk.{m.group(1)}.{m.group(2)}.weight {PACK.format(k='2.5')}")
            else:
                out.append(l)
        return out
    return {
        "ATT-early": retarget(lambda n, t: n in (3, 7) and t in ATT_T),
        "ATT-late": retarget(lambda n, t: n >= 11 and t in ATT_T),
        "ATT-19+": retarget(lambda n, t: n >= 19 and t in ATT_T),
        "ATT-19+-down": retarget_k(lambda n, t, k: n >= 19 and t in ATT_T and k > 2.5),
        "ATT-19+-up": retarget_k(lambda n, t, k: n >= 19 and t in ATT_T and k < 2.5),
        "ATTout-early": retarget(lambda n, t: n in (3, 7, 11, 15) and t == "attn_output"),
        "ATTnoout-early": retarget(lambda n, t: n in (3, 7, 11, 15) and t in ("attn_qg", "attn_k", "attn_v")),
        "ATT-L3": retarget(lambda n, t: n == 3 and t in ATT_T),
        "ATT-L7": retarget(lambda n, t: n == 7 and t in ATT_T),
        "FFN-early": retarget(lambda n, t: n <= 7 and t in ("ffn_gate_up", "ffn_down")),
        "SSMout-early": retarget(lambda n, t: n <= 7 and t == "ssm_out"),
    }


def arms(lines):
    """name -> new list of lines (round 1 arms; round 2 arms via arms2)"""
    trunk = [l for l in lines if TRUNK.match(l)]
    gdn_layers = sorted({int(TRUNK.match(l).group(1)) for l in trunk if TRUNK.match(l).group(2) == "ssm_qkv"})
    assert len(gdn_layers) == 48, gdn_layers

    def retarget(keep, k_pack="2.5"):
        out = []
        for l in lines:
            m = TRUNK.match(l)
            if m and keep(int(m.group(1)), m.group(2)):
                out.append(f"blk.{m.group(1)}.{m.group(2)}.weight {PACK.format(k=k_pack)}")
            else:
                out.append(l)
        return out

    def sub_line(prefix, new):
        assert sum(1 for l in lines if l.startswith(prefix)) == 1, prefix
        return [new if l.startswith(prefix) else l for l in lines]

    ab = []
    for l in lines:
        if l.startswith("act blk.") and "ssm_ab" in l:
            continue
        ab.append(l)
    for n in gdn_layers:
        ab += [f"drop blk.{n}.ssm_ab.weight", f"add blk.{n}.ssm_a.weight {EMB_BF16}", f"add blk.{n}.ssm_b.weight {EMB_BF16}"]
    return {
        "pick": list(lines),
        "E-t2875": sub_line("token_embd.weight ", f"token_embd.weight {EMB_T.format(k='2.875')}"),
        "E-bf16": sub_line("token_embd.weight ", f"token_embd.weight {EMB_BF16}"),
        "H-u4": sub_line("output.weight ", f"output.weight {HEAD.format(k='4')}"),
        "A-bf16ab": ab,
        "L0-K2.5": retarget(lambda n, t: n <= 7),
        "L8-K2.5": retarget(lambda n, t: 8 <= n <= 15),
        "ATT-K2.5": retarget(lambda n, t: t in ATT),
        "GDN-K2.5": retarget(lambda n, t: t in GDN),
    }


if __name__ == "__main__":
    src, outdir = sys.argv[1], sys.argv[2]
    want = sys.argv[3:]
    lines = [l.rstrip("\n") for l in open(src) if l.strip()]
    os.makedirs(outdir, exist_ok=True)
    A = arms(lines); A.update(arms2(lines))
    for name in want or A:
        open(f"{outdir}/w163-{name}.mix", "w").write("\n".join(A[name]) + "\n")
        print(name, len(A[name]), "lines")
