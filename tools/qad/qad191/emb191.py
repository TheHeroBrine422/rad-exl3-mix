#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""emb191.py SRC CB OUT.bf16 [JOBS] -- (w170, #191) a trellis token table as the served model holds it, for the QAD
student: every row of SRC's model.language_model.embed_tokens (an exl3i importer source, ourq's q-embed.safetensors)
decoded by the oracle (plugin exl3import/common/exl3i_decode.c exl3i_decode_rows, via libexl3iref.so: env EXL3IREF),
rounded RNE to bf16, written as a raw [248320, 5120] bf16 file (natural row order). w144's embref.py, writing a plain
file instead of a .rad entry. Parallel over 128-row blocks (fork; JOBS, default 12). Writes OUT.part, then renames."""
import ctypes, os, sys, time
import numpy as np
from multiprocessing import Pool
from safetensors import safe_open

SRC, CBN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
JOBS = int(sys.argv[4]) if len(sys.argv) > 4 else 12
CB = {"mul1": 0, "mul1i8": 1, "mul1i4": 2}[CBN]
LIB = os.environ["EXL3IREF"]
V, E = 248320, 5120
P = "model.language_model.embed_tokens"
with safe_open(f"{SRC}/q-embed.safetensors", "np") as f:
    tr = f.get_tensor(f"{P}.trellis"); suh = np.ascontiguousarray(f.get_tensor(f"{P}.suh")); svh = np.ascontiguousarray(f.get_tensor(f"{P}.svh"))
kt, nt, m = tr.shape; assert (kt * 16, nt * 16) == (E, V), tr.shape
REC = np.ascontiguousarray(tr.view(np.uint32).reshape(kt, nt, m // 2).transpose(1, 0, 2))   # table row tn, tiles in k order
del tr
PART = OUT + ".part"


class View(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_int64), ("cols", ctypes.c_int64), ("m", ctypes.c_int), ("cb", ctypes.c_int),
                ("record", ctypes.c_void_p), ("suh", ctypes.c_void_p), ("suh1", ctypes.c_void_p), ("svh", ctypes.c_void_p)]


def bf16(x):                                 # f32 -> bf16 bits, RNE (NaN kept a NaN)
    u = x.view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r[nan] = ((u[nan] >> 16) | 0x40).astype(np.uint16)
    return r


def run(blocks):
    lib = ctypes.CDLL(LIB)
    v = View(V, E, m, CB, REC.ctypes.data, suh.ctypes.data, None, svh.ctypes.data)
    out = np.memmap(PART, np.uint16, "r+", shape=(V, E))
    buf = np.empty((128, E), np.float32)
    for b in blocks:
        rc = lib.exl3i_decode_rows(ctypes.byref(v), ctypes.c_int64(b * 128), ctypes.c_int64(128), buf.ctypes.data_as(ctypes.c_void_p))
        assert rc == 0, rc
        out[b * 128:(b + 1) * 128] = bf16(buf.reshape(-1)).reshape(128, E)
    out.flush()
    return len(blocks)


if __name__ == "__main__":
    t = time.time(); nb = V // 128
    np.memmap(PART, np.uint16, "w+", shape=(V, E)).flush()
    parts = [list(range(i, nb, JOBS)) for i in range(JOBS)]
    with Pool(JOBS) as p: n = sum(p.map(run, parts))
    os.replace(PART, OUT)
    print(f"{OUT}: oracle rows of {SRC} ({CBN}, m {m}), {n} blocks, {time.time() - t:.0f} s")
