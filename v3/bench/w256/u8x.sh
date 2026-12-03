#!/bin/bash
# u8x: the slab form's f16 WMMA replaced by an iu8 WMMA on reinterpreted operands (wrong results): the WMMA time an int8 slab
# form would save (its decode8 costs about the f16 decode's VALU)
W=/data/w256; rm -rf $W/src-u8x; cp -r $W/src-fin2 $W/src-u8x
python3 - <<'PY'
p='/data/w256/src-u8x/plugins/exl3i/exl3i_nt.hip.h'; s=open(p).read()
a='''          const v8h wf = plan.decode(wb[u % PF][j]);
#pragma unroll
          for (int t = 0; t < MT; t++) acc[t][j] = mma(wf, af[t], acc[t][j]);'''
assert s.count(a)==1
s=s.replace(a,'''          const v8h wf = plan.decode(wb[u % PF][j]);
          typedef int i2x __attribute__((ext_vector_type(2)));
          typedef int i8x __attribute__((ext_vector_type(8)));
          const v4u wu = __builtin_bit_cast(v4u, wf);
          const i2x wa = {(int)(wu[0] ^ wu[2]), (int)(wu[1] ^ wu[3])};
#pragma unroll
          for (int t = 0; t < MT; t++) {
            const v4u au = __builtin_bit_cast(v4u, af[t]);
            const i2x ab = {(int)au[0], (int)au[1]};
            acc[t][j] = __builtin_bit_cast(v8f, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                true, wa, true, ab, __builtin_bit_cast(i8x, acc[t][j]), false));
          }''')
open(p,'w').write(s)
PY
cd $W; J=3 nice -n 19 ./bvar.sh u8x > logs/bvar-u8x.out 2>&1; tail -n 1 logs/bvar-u8x.out
