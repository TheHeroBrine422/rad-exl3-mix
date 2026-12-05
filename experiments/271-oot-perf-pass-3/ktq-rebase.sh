#!/bin/bash
# w271c ktq-rebase.sh REPO_WT OLD_BASE OLD_HEAD NEW_BASE -- replay OLD_BASE..OLD_HEAD onto NEW_BASE across keptn's KTQ rename
# (#80-#82: plugins/exl3i -> plugins/ktqi, exl3* / Exl3* / EXL3* identifiers -> ktq* / Ktq* / KTQ*). Per file a 3-way
# git merge-file: ours = NEW_BASE's file at the renamed path, base / theirs = the commit's parent / own file with the rename
# applied (so only the commit's own lines can differ from ours). docs/ files have no rename (keptn kept docs/PERFORMANCE.md).
# Commits keep author + date; the subject scope exl3i -> ktqi. Stops at the first conflict (left in the worktree).
set -e
W=$1; OB=$2; OH=$3; NB=$4
cd "$W"; git checkout -q --detach "$NB"
S='s/exl3/ktq/g;s/Exl3/Ktq/g;s/EXL3/KTQ/g'
for c in $(git rev-list --reverse "$OB..$OH"); do
  for f in $(git show --name-only --format= "$c"); do
    case $f in plugins/exl3i/*) nf=plugins/ktqi/${f#plugins/exl3i/}; nf=$(dirname $nf)/$(basename $nf | sed "$S"); m=1;; *) nf=$f; m=0;; esac
    t=$(mktemp -d)
    if [ $m = 1 ]; then git show "$c^:$f" | sed "$S" > $t/base; git show "$c:$f" | sed "$S" > $t/theirs
    else git show "$c^:$f" > $t/base; git show "$c:$f" > $t/theirs; fi
    if ! git merge-file -L ours -L base -L "$c" "$nf" $t/base $t/theirs; then echo "CONFLICT $c $nf"; rm -r $t; exit 1; fi
    rm -r $t; git add "$nf"
  done
  msg=$(git log -1 --format=%B "$c" | sed '1s/(exl3i)/(ktqi)/')
  GIT_AUTHOR_NAME="$(git log -1 --format=%an $c)" GIT_AUTHOR_EMAIL="$(git log -1 --format=%ae $c)" GIT_AUTHOR_DATE="$(git log -1 --format=%ad $c)" \
    git -c user.name=Hero -c user.email=caleb@calebgj.io commit -q -m "$msg"
  echo "$(git rev-parse --short $c) -> $(git rev-parse --short HEAD) $(git log -1 --format=%s)"
done
