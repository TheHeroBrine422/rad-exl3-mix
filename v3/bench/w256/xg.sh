#!/bin/bash
# expG: ks64b where every slice stores its partials and then runs the epilogue on its own sums (no counter, no early return)
W=/data/w256; rm -rf $W/src-expg; cp -r $W/src-ks64b $W/src-expg
python3 - <<'PY'
p='/data/w256/src-expg/plugins/exl3i/exl3i_nt.hip.h'; s=open(p).read()
i=s.index("// This slice's raw sums.")
a='''    __shared__ unsigned s_arrived;'''
j=s.index(a,i)
k=s.index('''        acc[t][j] = s;
      }
  }''',j)
s=s[:j]+'''    if constexpr (MT == 1) {
'''+s[j:k]+'''        acc[t][j] = s;
      }
    }
  }'''+s[k+len('''        acc[t][j] = s;
      }
  }'''):]
open(p,'w').write(s)
PY
cd $W; J=8 ./bvar.sh expg > logs/bvar-expg.out 2>&1 || { tail -30 logs/build-expg.log; exit 1; }
export PATH=/opt/rocm/bin:$PATH ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
for k in 2 8; do rm -rf rp/expg-ks$k; flock /root/card0.lock rocprofv3 --kernel-trace -d rp/expg-ks$k -o out -- build-expg/plugins/exl3i/bench_twopass build-expg/radiance_home/kernels/exl3i.so --rate 2 --modes a8 --m 64 --shapes down --reps 20 --ksplit $k > rp/expg-ks$k.txt 2>&1; python3 rpk.py rp/expg-ks$k/out_results.db | head -2; done
