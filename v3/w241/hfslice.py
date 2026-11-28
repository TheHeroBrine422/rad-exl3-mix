#!/usr/bin/env python3
"""hfslice.py URL OUT.rad PATTERN -- a sparse local copy of a remote RAD2 container holding only the weights whose name
matches PATTERN (regex), fetched with HTTP range requests: the header, string blob, directory, plane and encoding tables,
and each matching entry's data bytes, written at their file offsets into OUT (truncated to the remote size, so the
rest is holes). Enough for radmix to use OUT as a donor of those weights. Writes OUT.part, renamed when complete."""
import os, re, struct, sys, urllib.request
HDR = struct.Struct("<IIQ5Q" + "Q" * 18)
ENT = struct.Struct("<QQQII6qiiiIQQQ2Q")
ENC_SIZE = 24 + 24 + 4 + 4 + 8 * 64
CH = 64 << 20

def get(url, lo, n):
    out = bytearray()
    while len(out) < n:
        a = lo + len(out); b = min(lo + n, a + CH) - 1
        req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "hfslice"})
        with urllib.request.urlopen(req, timeout=120) as r:
            if r.status != 206: raise SystemExit(f"range not honoured: HTTP {r.status}")
            out += r.read()
    return bytes(out[:n])

def cstr(b, o): return "" if o == 0 else b[o:b.index(b"\0", o)].decode()

def main():
    url, out, pat = sys.argv[1], sys.argv[2], re.compile(sys.argv[3])
    h = HDR.unpack(get(url, 0, HDR.size))
    assert h[0] == 0x31444152 and h[1] == 2, "not RAD2"
    size = h[2]
    str_off, str_n, _, _, dir_off, dir_n, pl_off, pl_n, enc_off, enc_n = h[8:18]
    tables = [(0, HDR.size), (str_off, str_n), (dir_off, dir_n * ENT.size), (pl_off, pl_n * 16), (enc_off, enc_n * ENC_SIZE)]
    blobs = {o: get(url, o, n) for o, n in tables if n}
    S, D = blobs[str_off], blobs[dir_off]
    part = out + ".part"
    with open(part, "wb") as f:
        f.truncate(size)
        for o, b in blobs.items(): f.seek(o); f.write(b)
        tot = 0
        for i in range(dir_n):
            e = ENT.unpack_from(D, i * ENT.size)
            name = cstr(S, e[0])
            if not pat.search(name): continue
            off, nb = e[16], e[17]
            f.seek(off); f.write(get(url, off, nb)); tot += nb
            print(f"{name} offset {off} bytes {nb}", flush=True)
    os.rename(part, out)
    print(f"HFSLICE DONE {out}: {tot} weight bytes of a {size}-byte container", flush=True)

main()
