#!/usr/bin/env python3
"""reword.py -- git filter-branch --msg-filter for the PR branch (keptn's review: subjects <= 72 chars, scopes from CONTRIBUTING.md): maps a
commit's subject by the table below and keeps the body (B: a body for a commit that had none).
Trees are untouched (message filter only). Usage: git filter-branch -f --msg-filter 'python3 .../reword.py' origin/main..HEAD"""
import sys
M = {
 "perf(exl3i): drop the mad GEMV's waves_per_eu pin, fused A8 GEMM at (6,6) [measurement pending]": "perf(exl3i): drop the mad GEMV waves_per_eu pin, A8 GEMM at (6,6)",
 "perf(exl3i): KS for the staged-slab form (17..64 rows, the speculative verify)": "perf(exl3i): K split for the slab form at 17..64 rows",
 "perf(exl3i): the decode form over rows rotated once (no per-workgroup GSCR past 1.5M values)": "perf(exl3i): rotate the decode form's rows once past 1.5M values",
 "perf(exl3_arch): AQ producers from 129 rows, the exl3i A8 path's threshold (was 512)": "perf(exl3i): issue AQ producers from 129 rows (was 512)",
 "perf(exl3i): KS for the staged-slab form up to 128 rows (two workgroup rows)": "perf(exl3i): K split for the slab form up to 128 rows",
 "perf(exl3i): the slab form's tiles a workgroup row from the row count (2 / 3 at 17..48 rows)": "perf(exl3i): 2 / 3 slab tiles a workgroup row at 17..48 rows",
 "test(exl3i): bench_twopass --fuseoff (the A8 path's two passes, EXL3I_PIN_A8_FUSE_OFF)": "test(exl3i): add bench_twopass --fuseoff (the A8 path's two passes)",
 "perf(exl3i): INT8 VERIFY -- opt-in int8 rows for 17..128-row launches (EXL3I_INT8_VERIFY=1, default off)": "perf(exl3i): add opt-in INT8 VERIFY for 17..128-row launches",
 "perf(exl3i): exl3i_actq's rmsnorm spreads a row over several workgroups up to 128 rows (was 8)": "perf(exl3i): split exl3i_actq's rmsnorm rows up to 128 rows (was 8)",
 "perf(exl3i): DQ in the slab form's KS instances (17..128 rows: grid indices into the WMMAs, the step after the sums)": "perf(exl3i): feed grid indices to the slab form's KS WMMAs (DQ)",
 "perf(exl3i): INT8 VERIFY's rows through LDS at 29..32 rows too (the DFlash2 batch-4 verify)": "perf(exl3i): stage INT8 VERIFY rows through LDS at 29..32 rows too",
 "docs(exl3i): nt_pass_i8's row-fragment comment (the two dwords at 4 h and 8 + 4 h since the exchange went)": "docs(exl3i): fix nt_pass_i8's row-fragment comment",
 "perf(exl3i): INT8 VERIFY folds each block's int sums exactly (no 1.5 2^23 bias)": "perf(exl3i): fold INT8 VERIFY's block sums exactly (no 2^23 bias)",
 "docs: PERFORMANCE.md (paths by row count, speed / quality vs main, EXL3I_INT8_VERIFY guidance)": "docs(exl3i): add PERFORMANCE.md (paths, speed, quality, INT8 VERIFY)",
 "docs: PERFORMANCE.md in plain ASCII (main's STE01 lint)": "docs(exl3i): make PERFORMANCE.md plain ASCII (STE01 lint)",
 "docs: PERFORMANCE.md R9700 table (bpw x context x TP, DFlash2 batches, prefill / TTFT)": "docs(exl3i): add the R9700 table to PERFORMANCE.md",
}
B = {   # bodies for commits that had none and whose old subject carried the detail
 "perf(exl3i): drop the mad GEMV's waves_per_eu pin, fused A8 GEMM at (6,6) [measurement pending]":
 "exl3i_mad_gemv_kernel: no amdgpu_waves_per_eu attribute (it pinned (8,8)\nbelow 4 rows). Batch-1 decode step with the speculative drafter off:\nx0.76 on an RX 9070 XT, x0.80 (2.00 bpw) .. x0.87 (6.00 bpw) on an R9700;\n0 VGPR spills at every rate (the pinned build spilled in 128 of 176\ninteger specializations).\n\nexl3i_a8_gemmd_kernel: (6,6), was (5,5): +3-4 % prefill on the RX 9070 XT.\nSee the follow-up commit for the R9700 measurement of this attribute.",
}
msg = sys.stdin.read(); lines = msg.split("\n"); subj = lines[0]
if subj in M:
    new = M[subj]; assert len(new) <= 72, new
    body = "\n".join(lines[1:]).strip("\n")
    if not body and subj in B: body = B[subj]
    msg = new + ("\n\n" + body + "\n" if body else "\n")
sys.stdout.write(msg)
