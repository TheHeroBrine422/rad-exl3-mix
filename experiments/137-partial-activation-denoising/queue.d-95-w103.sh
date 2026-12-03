# w103 #137 (A-15 partial activation denoising rho sweep, 0.8B; experiments/137-partial-activation-denoising/RULES.md, committed dc45f47).
# Runs the snapshot /data/yb/w103/snap/run.sh (idempotent; re-snapshot after editing the repo copy). ~3 h, gpu.lock per unit.
# Stop: touch /data/yb/w103/STOP + /data/queue.d/95-w103.off.
CMD="nice -n 19 bash /data/yb/w103/snap/run.sh"
DONE='grep -q "W103 DONE" /data/yb/w103/result.txt'
LOG=/data/yb/w103/run.out
MATCH="[w]103/snap/run.sh"
