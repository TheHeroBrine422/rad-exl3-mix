#!/usr/bin/env python3
"""hashdiff.py A.rad B.rad -- every weight of two RAD2 containers compared by content (sha256 of name, shape, the encoding
struct and each plane's bytes, as tools/store/scan.py's vid) and the metadata tables byte-compared: prints the weights only in A,
only in B, and in both but different, then SAME / DIFF counts. The franken check: A and B should differ only in the head."""
import hashlib, struct, sys
HDR = struct.Struct("<IIQ5Q" + "Q" * 18)
ENT = struct.Struct("<QQQII6qiiiIQQQ2Q")
ENC_SIZE = 24 + 24 + 4 + 4 + 8 * 64
CH = 1 << 24
def cstr(b, o): return "" if o == 0 else b[o:b.index(b"\0", o)].decode()
def vids(path):
    out = {}
    with open(path, "rb") as f:
        h = HDR.unpack(f.read(HDR.size))
        str_off, str_n, _, _, dir_off, dir_n, pl_off, pl_n, enc_off, enc_n = h[8:18]
        f.seek(str_off); S = f.read(str_n); f.seek(dir_off); D = f.read(dir_n * ENT.size)
        f.seek(pl_off); P = f.read(pl_n * 16); f.seek(enc_off); E = f.read(enc_n * ENC_SIZE)
        for i in range(dir_n):
            e = ENT.unpack_from(D, i * ENT.size)
            name, shape = cstr(S, e[0]), list(e[5:5 + e[4]])
            hs = hashlib.sha256(repr((name, shape, cstr(S, e[1]), cstr(S, e[2]))).encode())
            hs.update(E[e[3] * ENC_SIZE:(e[3] + 1) * ENC_SIZE])
            for p in range(e[14]):
                po, pn = struct.unpack_from("<QQ", P, (e[15] + p) * 16)
                hs.update(struct.pack("<QQ", po - e[16], pn)); f.seek(po); left = pn
                while left:
                    b = f.read(min(CH, left)); hs.update(b); left -= len(b)
            out[name] = hs.hexdigest()
    return out
a, b = vids(sys.argv[1]), vids(sys.argv[2])
for n in sorted(set(a) - set(b)): print("only A", n)
for n in sorted(set(b) - set(a)): print("only B", n)
diff = [n for n in sorted(set(a) & set(b)) if a[n] != b[n]]
for n in diff: print("DIFF", n)
print(f"HASHDIFF same {len(set(a) & set(b)) - len(diff)} diff {len(diff)} onlyA {len(set(a) - set(b))} onlyB {len(set(b) - set(a))}")
