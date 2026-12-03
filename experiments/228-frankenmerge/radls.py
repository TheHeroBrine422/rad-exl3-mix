#!/usr/bin/env python3
"""radls.py RAD [PATTERN] -- list a RAD2 container's weights (name, shape, scheme, plane dtypes / names, bytes) and,
with --meta, its metadata keys matching PATTERN. Header layout as tools/store/scan.py."""
import re, struct, sys
HDR = struct.Struct("<IIQ5Q" + "Q" * 18)
ENT = struct.Struct("<QQQII6qiiiIQQQ2Q")
ENC_SIZE = 24 + 24 + 4 + 4 + 8 * 64
def cstr(b, o): return "" if o == 0 else b[o:b.index(b"\0", o)].decode()
def main():
    a = sys.argv[1:]; meta = "--meta" in a; a = [x for x in a if x != "--meta"]
    path = a[0]; pat = re.compile(a[1]) if len(a) > 1 else None
    with open(path, "rb") as f:
        h = HDR.unpack(f.read(HDR.size))
        str_off, str_n, _, _, dir_off, dir_n, pl_off, pl_n, enc_off, enc_n = h[8:18]
        f.seek(str_off); S = f.read(str_n); f.seek(dir_off); D = f.read(dir_n * ENT.size)
        f.seek(pl_off); P = f.read(pl_n * 16); f.seek(enc_off); E = f.read(enc_n * ENC_SIZE)
    print("arch/recipe/created:", [cstr(S, o)[:80] for o in h[3:8]])
    tot = 0
    for i in range(dir_n):
        e = ENT.unpack_from(D, i * ENT.size)
        name = cstr(S, e[0]); tot += e[17]
        if pat and not pat.search(name): continue
        eb = E[e[3] * ENC_SIZE:(e[3] + 1) * ENC_SIZE]
        scheme = eb[:24].split(b"\0")[0].decode(); sub = eb[24:48].split(b"\0")[0].decode()
        planes = []
        for p in range(8):
            pb = eb[56 + 64 * p:56 + 64 * (p + 1)]
            nm = pb[:24].split(b"\0")[0].decode()
            if nm: planes.append(f"{nm}:dt{struct.unpack_from('<I', pb, 24)[0]:#x}")
        print(f"{name}\t{list(e[5:5 + e[4]])}\t{scheme}/{sub}\tq={cstr(S, e[1])}\topt={cstr(S, e[2])[:120]}\tbytes={e[17]}\tplanes={e[14]} {planes}")
    print("total weight bytes", tot)
main()
