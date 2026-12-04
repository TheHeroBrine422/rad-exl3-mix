#!/usr/bin/env python3
"""ks256.py SRC -- w261 experiment (not in the oot repo): the slab form's K split (and DQ) up to 256 rows instead of 128, for f16-act
containers whose 129..511-row launches take the unsplit slab. Patches SRC/plugins/exl3i in place: EXL3I_KS_MAX_ROWS 256, nt_slab_mt keeps
4 tiles a workgroup row past 128 rows, ks_scratch's bands add 256."""
import sys
r = sys.argv[1] + "/plugins/exl3i/"
def sub(f, a, b):
    s = open(r + f).read(); assert a in s, (f, a[:50]); open(r + f, "w").write(s.replace(a, b, 1))
sub("exl3i_dev.h", "#define EXL3I_KS_MAX_ROWS 128", "#define EXL3I_KS_MAX_ROWS 256")
sub("exl3i_nt.hip.h", "  return tiles <= 4 ? tiles : (tiles + 1) / 2;", "  return tiles <= 4 ? tiles : tiles <= 8 ? (tiles + 1) / 2 : 4;")
sub("nt.c", "static const int64_t band[3] = { 16, EXL3I_KS_SLAB_ROWS, EXL3I_KS_MAX_ROWS };", "static const int64_t band[4] = { 16, EXL3I_KS_SLAB_ROWS, 128, EXL3I_KS_MAX_ROWS };")
sub("nt.c", "for (int i = 0; i < 3; ++i) {\n        const int64_t T = g->M < band[i]", "for (int i = 0; i < 4; ++i) {\n        const int64_t T = g->M < band[i]")
print("patched")
