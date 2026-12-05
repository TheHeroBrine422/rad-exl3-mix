#!/bin/bash
# w271 sync.sh NAME [REV|WT] -- copy the radiance-exl3-oot tree (git REV, default HEAD; WT = HEAD + the working tree's edits, untracked
# files included) to box2 /data/q27/w271/src-NAME (plain ssh: ssh-box2.sh eats stdin). w271c: src-NAME is a git clone (a bundle of
# REV + the release tags), because keptn's tools test (ktq_tools_unit_test) runs `git log <release tag>..HEAD` in the source dir.
set -eu
N=$1; REV=${2:-HEAD}; R=${OOT:-/workspace/forks/radiance-exl3-oot}   # OOT=/workspace/forks/radiance-exl3-oot-pr: the PR worktree
S="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -i /workspace/card_session_ed25519 -p 2241 root@127.0.0.1"
cd $R
C=$REV; [ "$REV" = WT ] && C=HEAD
H=$(git rev-parse --short $C); T=$(mktemp -d)
git branch -f w271-sync $C >/dev/null
git bundle create -q $T/src.bundle refs/heads/w271-sync $(git tag -l 'exl3-*' | sed 's|^|refs/tags/|')
git branch -D w271-sync >/dev/null
D=/data/q27/w271/src-$N
$S "mkdir -p /data/q27/w271/bundles && cat > /data/q27/w271/bundles/$N.bundle" < $T/src.bundle
$S "rm -rf $D && git clone -q -b w271-sync /data/q27/w271/bundles/$N.bundle $D && echo $H > $D/REV"
if [ "$REV" = WT ]; then   # overlay the working tree: tracked files as edited + untracked ones not ignored
  git ls-files -z --cached --others --exclude-standard | xargs -0 tar c --ignore-failed-read 2>/dev/null | $S "tar x -C $D && echo $H+wt > $D/REV"
  H=$H+wt
fi
rm -r $T; echo synced $N $H
