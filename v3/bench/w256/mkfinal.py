# mkfinal.py -- w256c's final e2e list (keptn's main as `mainz`, the branch head as `fin3`, INT8 VERIFY on as `i8on`), pass 2 reversed
R2 = "rel/host-emb/qwen3.8-27b-exl3-v3-2.00bpw.rad"; R3 = "rel/host-emb/qwen3.8-27b-exl3-v3-3.00bpw.rad"
E = "''"
rows = [  # (nseq, file tag, rad, df, maxlen, args, builds)
    (2, "he2", R2, "off", 16448, f"--pf 2k,8k,16k --dec1 0,8k --batches {E}", "A", ["mainz", "fin3"]),
    (8, "he2", R2, "off", 4096, f"--pf {E} --dec1 {E} --batches 4,8", "B", ["mainz", "fin3"]),
    (2, "he2", R2, "on", 16448, f"--pf 2k,8k,16k --dec1 0,8k --batches {E}", "A", ["mainz", "fin3"]),
    (8, "he2", R2, "on", 4096, f"--pf {E} --dec1 {E} --batches 4,8", "B", ["mainz", "fin3", "i8on"]),
    (2, "he2", R2, "off", 16448, f"--pf 200,400 --dec1 {E} --batches {E} --runs 5", "C", ["mainz", "fin3"]),
    (2, "he2", R2, "off", 16448, f"--pf {E} --dec1 0 --batches {E} --runs 5", "D", ["mainz", "fin3", "i8on"]),
    (2, "he2", R2, "on", 16448, f"--pf {E} --dec1 0 --batches {E}", "D", ["mainz", "fin3", "i8on"]),
    (12, "he2", R2, "on", 1024, f"--pf {E} --dec1 {E} --batches 12", "F", ["mainz", "fin3", "i8on"]),
    (2, "he3", R3, "off", 16448, f"--pf 2k,8k,16k --dec1 0,8k --batches {E}", "A", ["mainz", "fin3"]),
    (8, "he3", R3, "on", 4096, f"--pf {E} --dec1 {E} --batches 4,8", "B", ["mainz", "fin3", "i8on"]),
]
out = []
for p, rr in ((1, rows), (2, rows[::-1])):
    for n, ft, rad, df, ml, args, typ, bs in rr:
        for b in (bs if p == 1 else bs[::-1]):
            env = f"NSEQ={n}" + (",EXL3I_INT8_VERIFY=1" if b == "i8on" else "")
            tag = f"sp-{b}-{ft}-df{df}-{typ}" + ("" if p == 1 else "-r2")
            out.append(f"{env} {b} {tag} {rad} ram {df} {ml} {args}")
print("\n".join(out))
