#!/bin/bash
# expNG: ksc without the decode form's in-workgroup GSCR rotation (results wrong): its cost at T 2..16
W=/data/w256; rm -rf $W/src-expng; cp -r $W/src-ksc $W/src-expng
python3 - <<'PY'
p='/data/w256/src-expng/plugins/exl3i/exl3i_nt.hip.h'; s=open(p).read()
a='  if constexpr (!PREP) {\n    const int nrows'
assert s.count(a)==1; s=s.replace(a,'  if constexpr (!PREP && false) {\n    const int nrows'); open(p,'w').write(s)
PY
cd $W; J=8 ./bvar.sh expng > logs/bvar-expng.out 2>&1 || exit 1
