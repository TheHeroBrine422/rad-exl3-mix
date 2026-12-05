# w271c verification summaries (box2 R9700 HIP 3, stock radiance 2.5.0 SDK e96d7d3f)

- `verify-acebe22-2.5.0.sum`: `-2` rebased onto keptn main e6bd56b (acebe22); `verify-kopts-2.5.0.sum`: + kernel options (= 6349400 /
  0d50901's code). `experiments/271-oot-perf-pass-3/verify.sh` with `KTQNAMES=1` (keptn main's verify_oot.sh still expects the exl3
  plugin file names; a renamed copy runs from tools-w271/) and test_aq's oracle from libgeneric.so (radiance 2.5.0 moved the unfused rows).
- `host-kopts-2.5.0.txt`: host-only build + host ctests of the kernel-options tree (`hostk.sh k`).
