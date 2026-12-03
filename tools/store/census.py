#!/usr/bin/env python3
"""census.py CONTAINER.rad [--mix MIXFILE] [--recipe RECIPE] [--json OUT] -- what a container holds, weight by weight:
scheme (exl3 / exl3i / plain / affine ...), the trellis rate K and codebook, the activation mode (metadata key
exl3.act.<weight>, f16 when absent), the bytes, and the real bpw (bytes x 8 / 26,895,998,464). design/v3.md §1c.4: the
container must be what the mix says before a KLD means anything.

--mix: radmix's mix file ("<weight> <donor.rad>", "act <weight> <mode>", "add <weight> <donor.rad>", "drop <weight>": #178-02's
       radmix add / drop lines). Each named (or added) weight is checked byte-for-byte
       against its donor's entry (encoding struct, planes' bytes -- the same identity as tools/store/scan.py's vid), and each
       act line against the container's metadata; weights the mix does not name must equal the BASE given by --base, and
       (with --base) a weight with no act line must keep BASE's mode (radmix's rule). With --base, every BASE weight the
       mix does not drop must be in the container, and a dropped one must not be (nor its act key).
--recipe: rad-convert's recipe ("PATTERN QUANTISER key=value ..."; "@" = the one stored in the container): each weight's quantiser and, for exl3 / exl3i,
       rate= / bits= / codebook= checked against the stored encoding (first matching pattern wins, as rad-convert).
--fast: with --mix / --base, compare each weight's encoding struct and plane sizes only, not its bytes (seconds instead of
       reading every weight; radmix clones by reference, so a wrong donor shows in the encoding). The default hashes.
Donor names: with --mix, a donor named like a level pack (q27v3-<stamp>-k<K>-<i8|i4|mul1>[-s<scales>].rad) must hold
       that K and codebook (catches a mis-built donor pack, which the byte check against the same donor cannot); an
       embedding donor (emb-t-<i8|m1>-K<K>.rad, #174-02 / #174-03) must hold token_embd.weight at that K and codebook.
Expectations (what the caller intends, beyond the mix; each mismatch is a MISMATCH line, w142 #178 / mining B2):
  --expect-act MODE        every trunk trellis weight (blk.*, exl3 / exl3i) has activation mode MODE (e.g. a8g128)
  --expect-codebook CB     every trellis weight of the trunk and head is in codebook CB (mul1i8, mul1i4, mul1, mad);
                           the token table is checked by --expect-emb only (#174-03: a mad trunk with a mul1i8 trellis
                           embedding is the V3 menu's normal case)
  --expect-head PATTERN    output.weight's form matches PATTERN (fnmatch), e.g. 'exl3i mul1i8 K* r16' for a release,
                           'plain - bf16' for the search's dequantized head donors
  --expect-emb PATTERN     token_embd.weight's form, the same way; the keyword `trellis` (#174-03, w157) = the V3 menu's
                           trellis embedding: exl3i, codebook mul1i8 or mul1, natural row order, K a multiple of 1/8 in
                           1.5..8 (embed_exl3i serves it from the stored record)
  --max-version N          no exl3i weight needs a reader newer than encoding version N (exl3i_encoding.h: 1 base,
                           2 codebook mul1i4, 3 R16 row order)
A weight's form: "<scheme> <codebook> K<K> <r16|nat>" for exl3i, "<scheme> <codebook> K<K>" for exl3, otherwise
"<scheme> <transform or -> <dtype of the first plane>".
Exit 1 on any mismatch. Prints a summary table by (scheme, K, codebook, act, version, rows) and the head / embedding forms."""
import collections, fnmatch, hashlib, json, os, re, struct, sys

HDR = struct.Struct("<IIQ5Q" + "Q" * 18)
ENT = struct.Struct("<QQQII6qiiiIQQQ2Q")
KV = struct.Struct("<QIIQ")
ENC_SIZE = 24 + 24 + 4 + 4 + 8 * 64
PLANE = struct.Struct("<24sIIqqqq")
assert ENT.size == 136 and PLANE.size == 64 and KV.size == 24
MAGIC, VER, CH = 0x31444152, 2, 1 << 24
UK = {22: 1, 20: 2, 24: 3, 19: 4, 26: 5, 28: 6, 30: 7, 9: 8}           # RAD_U1..RAD_U8 (abi/rad_types.h) -> K
DT = {1: "f32", 2: "f16", 3: "bf16", 8: "i8", 9: "u8", 13: "u32", 37: "u16", **{k: f"u{v}" for k, v in UK.items()}}
PARAMS = 26_895_998_464


def cstr(S, o): return "" if o == 0 else S[o:S.index(b"\0", o)].decode()


class Rad:
    def __init__(self, path):
        self.path = path; self.f = open(path, "rb")
        h = HDR.unpack(self.f.read(HDR.size))
        if h[0] != MAGIC or h[1] != VER: sys.exit(f"{path}: not RAD2")
        self.size = os.path.getsize(path)
        (so, sn, mo, mn, do, dn, po, pn, eo, en) = h[8:18]
        rd = lambda o, n: (self.f.seek(o), self.f.read(n))[1]
        S, D, P, E = rd(so, sn), rd(do, dn * ENT.size), rd(po, pn * 16), rd(eo, en * ENC_SIZE)
        M = rd(mo, mn * KV.size)
        self.recipe = cstr(S, h[6])
        self.meta = {}
        for i in range(mn):
            k, t, _, v = KV.unpack_from(M, i * KV.size)
            self.meta[cstr(S, k)] = cstr(S, v) if t == 2 else v
        self.w = {}
        for i in range(dn):
            e = ENT.unpack_from(D, i * ENT.size)
            eb = E[e[3] * ENC_SIZE:(e[3] + 1) * ENC_SIZE]
            planes = [struct.unpack_from("<QQ", P, (e[15] + p) * 16) for p in range(e[14])]
            self.w[cstr(S, e[0])] = dict(quant=cstr(S, e[1]), opts=cstr(S, e[2]), shape=list(e[5:5 + e[4]]), enc=eb,
                                         planes=planes, bytes=sum(n for _, n in planes), offset=e[16])

    def ident(self, name, fast=False):   # tools/store/scan.py's vid: name, shape, encoding struct, each plane's bytes
        w = self.w[name]; hs = hashlib.sha256(json.dumps([name, w["shape"]]).encode()); hs.update(w["enc"])
        if fast:                         # --fast: the plane sizes, not their bytes
            hs.update(json.dumps([pn for _, pn in w["planes"]]).encode()); return hs.hexdigest()[:32]
        for po, pn in w["planes"]:
            hs.update(struct.pack("<QQ", po - w["offset"], pn)); self.f.seek(po); left = pn
            while left:
                b = self.f.read(min(CH, left)); hs.update(b); left -= len(b)
        return hs.hexdigest()[:32]


def describe(eb):
    """(scheme, K, codebook, detail) of a stored encoding (rows / version: describe2)"""
    return describe2(eb)[:4]


def describe2(eb):
    """(scheme, K, codebook, detail, rows, version, form) of a stored encoding"""
    scheme = eb[:24].split(b"\0")[0].decode(); tr = eb[24:48].split(b"\0")[0].decode()
    n = struct.unpack_from("<I", eb, 48)[0]
    pl = [PLANE.unpack_from(eb, 56 + 64 * i) for i in range(n)]
    roles = [p[0].split(b"\0")[0].decode() for p in pl]
    if scheme == "exl3i":                      # "<codebook>/h128/k<rate>[/r16]" (exl3i_encoding.h)
        r16 = tr.endswith("/r16")
        cb, _, k = (tr[:-4] if r16 else tr).partition("/h128/k")
        rows = "r16" if r16 else "nat"; ver = 3 if r16 else 2 if cb == "mul1i4" else 1
        return scheme, k, cb, "+".join(roles), rows, ver, f"{scheme} {cb} K{k} {rows}"
    if scheme == "exl3":
        ci = roles.index("codes") if "codes" in roles else 0
        k, cb = str(UK.get(pl[ci][1], "?")), tr.split("/")[0]
        return scheme, k, cb, "+".join(roles), "", "", f"{scheme} {cb} K{k}"
    dt = DT.get(pl[0][1], str(pl[0][1])) if pl else "?"
    return scheme, "", "", f"{tr or '-'} {dt}", "", "", f"{scheme} {tr or '-'} {dt}"


def main():
    a = sys.argv[1:]
    def opt(k):
        if k in a: i = a.index(k); v = a[i + 1]; del a[i:i + 2]; return v
    mix, recipe, js, base = opt("--mix"), opt("--recipe"), opt("--json"), opt("--base")
    e_act, e_cb, e_head, e_emb, maxv = (opt("--expect-act"), opt("--expect-codebook"), opt("--expect-head"),
                                        opt("--expect-emb"), opt("--max-version"))
    fast = "--fast" in a
    if base and not mix: sys.exit("census: --base is only checked together with --mix (w149: --base alone compared nothing and still printed [checked: base])")
    if fast: a.remove("--fast")
    R = Rad(a[0]); bad = []
    rows = []
    for name, w in R.w.items():
        sch, k, cb, det, ro, ver, form = describe2(w["enc"])
        act = R.meta.get(f"exl3.act.{name}", "f16") if sch in ("exl3", "exl3i") else ""
        rows.append(dict(name=name, scheme=sch, K=k, codebook=cb, act=act, planes=det, bytes=w["bytes"],
                         quantizer=w["quant"], options=w["opts"], rows=ro, version=ver, form=form))
    by = {r["name"]: r for r in rows}
    if recipe:   # first matching rule wins (rad-convert)
        text = R.recipe if recipe == "@" else open(recipe).read()
        rules = [l.split() for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
        for r in rows:
            rule = next((x for x in rules if fnmatch.fnmatchcase(r["name"], x[0])), None)
            if not rule: continue
            kv = dict(t.split("=", 1) for t in rule[2:] if "=" in t)
            if r["quantizer"] and r["quantizer"] != rule[1]: bad.append(f"{r['name']}: quantiser {r['quantizer']}, recipe {rule[1]}")
            if rule[1] in ("exl3", "exl3i"):
                if r["scheme"] != rule[1]: bad.append(f"{r['name']}: scheme {r['scheme']}, recipe {rule[1]}")
                want_k = kv.get("rate", kv.get("bits"))
                if want_k and r["K"] != want_k: bad.append(f"{r['name']}: K {r['K']}, recipe {want_k}")
                if "codebook" in kv and r["codebook"] != kv["codebook"]: bad.append(f"{r['name']}: codebook {r['codebook']}, recipe {kv['codebook']}")
    if mix:
        donors = {}; acts = {}; named = set(); dropped = set()
        for l in open(mix):
            t = l.split("#", 1)[0].split()
            if len(t) == 3 and t[0] == "act": acts[t[1]] = t[2]
            elif len(t) == 3 and t[0] == "add": named.add(t[1]); donors.setdefault(t[2], []).append(t[1])
            elif len(t) == 2 and t[0] == "drop": dropped.add(t[1])
            elif len(t) == 2: named.add(t[0]); donors.setdefault(t[1], []).append(t[0])
        for n in dropped:
            if n in R.w: bad.append(f"{n}: dropped by the mix, still in the container")
            if f"exl3.act.{n}" in R.meta: bad.append(f"{n}: dropped by the mix, its act key is still set")
        for d, names in donors.items():
            D_ = Rad(d)
            for n in names:
                if n not in R.w: bad.append(f"{n}: named by the mix, not in the container"); continue
                if n not in D_.w: bad.append(f"{n}: not in donor {d}"); continue
                if R.ident(n, fast) != D_.ident(n, fast): bad.append(f"{n}: differs from donor {os.path.basename(d)}")
            m = re.search(r"^emb-t-(i8|m1)-K([0-9.]+)\.rad$", os.path.basename(d))
            if m:                          # an embedding donor: its name says K and codebook of token_embd
                wcb, wk = {"i8": "mul1i8", "m1": "mul1"}[m.group(1)], m.group(2)
                for n in names:
                    r = by.get(n)
                    if n != "token_embd.weight": bad.append(f"{n}: taken from embedding donor {os.path.basename(d)}")
                    elif r and (r["scheme"] != "exl3i" or float(r["K"]) != float(wk) or r["codebook"] != wcb):
                        bad.append(f"{n}: {r['form']}, donor named K{wk} {wcb} ({os.path.basename(d)})")
            m = re.search(r"-k([0-9.]+)-(i8|i4|mul1)(-s[0-9a-f]+)?\.rad$", os.path.basename(d))
            if m:                          # a level pack: its name says K and codebook
                wk, wcb = m.group(1), {"i8": "mul1i8", "i4": "mul1i4", "mul1": "mul1"}[m.group(2)]
                for n in names:
                    r = by.get(n)
                    if r and r["scheme"] in ("exl3", "exl3i") and (float(r["K"]) != float(wk) or r["codebook"] != wcb):
                        bad.append(f"{n}: K{r['K']} {r['codebook']}, donor named k{wk} {wcb} ({os.path.basename(d)})")
        for n, m in acts.items():
            if R.meta.get(f"exl3.act.{n}") != m: bad.append(f"{n}: act {R.meta.get(f'exl3.act.{n}')}, mix {m}")
        if base:
            B = Rad(base)
            for n in R.w:
                if n in named: continue
                if n not in B.w or R.ident(n, fast) != B.ident(n, fast): bad.append(f"{n}: not named by the mix and differs from base")
            for n in B.w:                  # every BASE weight is kept unless dropped
                if n not in R.w and n not in dropped: bad.append(f"{n}: in base, not dropped by the mix, missing")
                if n in dropped and n in named: bad.append(f"{n}: both dropped and named by the mix")
            for n in R.w:                  # no act line: radmix keeps BASE's metadata, so the mode must be BASE's
                ak = f"exl3.act.{n}"
                if n not in acts and R.meta.get(ak) != B.meta.get(ak):
                    bad.append(f"{n}: act {R.meta.get(ak) or 'f16 (unset)'}, the mix has no act line and base has {B.meta.get(ak) or 'f16 (unset)'}")
    trel = [r for r in rows if r["scheme"] in ("exl3", "exl3i")]
    if e_act:
        for r in trel:
            if r["name"].startswith("blk.") and r["act"] != e_act: bad.append(f"{r['name']}: act {r['act']}, expected {e_act}")
    if e_cb:
        for r in trel:
            if r["name"] != "token_embd.weight" and r["codebook"] != e_cb:
                bad.append(f"{r['name']}: codebook {r['codebook']}, expected {e_cb}")
    if e_emb == "trellis":                 # #174-03: the menu's trellis embedding (embed_exl3i)
        r = by.get("token_embd.weight")
        ok = bool(r) and r["scheme"] == "exl3i" and r["codebook"] in ("mul1i8", "mul1") and r["rows"] == "nat"
        if ok:
            try: k8 = float(r["K"]) * 8; ok = abs(k8 - round(k8)) < 1e-9 and 12 <= round(k8) <= 64
            except ValueError: ok = False
        if not ok: bad.append(f"token_embd.weight: form {r['form'] if r else 'absent'}, expected trellis "
                              "(exl3i mul1i8 | mul1, K a multiple of 1/8 in 1.5..8, nat)")
        e_emb_pat = None
    else: e_emb_pat = e_emb
    for n, pat in (("output.weight", e_head), ("token_embd.weight", e_emb_pat)):
        if pat and (n not in by or not fnmatch.fnmatchcase(by[n]["form"], pat)):
            bad.append(f"{n}: form {by[n]['form'] if n in by else 'absent'}, expected {pat}")
    if maxv:
        for r in trel:
            if r["version"] and int(r["version"]) > int(maxv): bad.append(f"{r['name']}: encoding version {r['version']} > {maxv} ({r['form']})")
    # summary
    agg = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        key = (r["scheme"], r["K"], r["codebook"], r["act"], str(r["version"]), r["rows"]); agg[key][0] += 1; agg[key][1] += r["bytes"]
    print(f"{os.path.basename(a[0])}: {len(rows)} weights, {R.size * 8 / PARAMS:.4f} bpw (file), "
          f"{sum(r['bytes'] for r in rows) * 8 / PARAMS:.4f} bpw (weights)")
    print(f"  {'scheme':<8} {'K':>6} {'codebook':<8} {'act':<8} {'ver':>3} {'rows':<4} {'n':>4} {'GB':>8}")
    for (s, k, c, ac, v, ro), (n, b) in sorted(agg.items(), key=lambda x: -x[1][1]):
        print(f"  {s:<8} {k:>6} {c:<8} {ac:<8} {v:>3} {ro:<4} {n:>4} {b / 1e9:>8.3f}")
    for n in ("output.weight", "token_embd.weight"):
        if n in by: print(f"  {n:<18} {by[n]['form']}  {by[n]['bytes'] / 1e9:.3f} GB" + (f"  act {by[n]['act']}" if by[n]["act"] else ""))
    if js: json.dump(dict(container=a[0], bytes=R.size, weights=rows, mismatches=bad), open(js, "w"), indent=1)
    for b in bad[:40]: print("MISMATCH", b)
    if len(bad) > 40: print(f"... {len(bad) - 40} more")
    checked = " ".join(x for x, v in (("recipe", recipe), ("mix", mix), ("base", base), ("act", e_act), ("codebook", e_cb),
                                      ("head", e_head), ("emb", e_emb), ("version", maxv)) if v) + (" (fast)" if fast and (mix or base) else "")
    print("CENSUS", "PASS" if not bad else f"FAIL ({len(bad)})", f"[checked: {checked or 'nothing (summary only)'}]")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
