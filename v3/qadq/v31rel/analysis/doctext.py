import sys, json, numpy as np, os
from tokenizers import Tokenizer
tok=Tokenizer.from_file(sys.argv[1]); g=os.path.realpath(sys.argv[2]); di=int(sys.argv[3])
m=json.load(open(f"{g}/kld.json")); toks=np.fromfile(f"{g}/tokens.i32",np.int32)
starts=np.cumsum([0]+[int(d["tokens"]) for d in m["docs"]])
d=m["docs"][di]; t=toks[starts[di]:starts[di+1]]
assert len(t)==int(d["tokens"])
txt=tok.decode(t.tolist(), skip_special_tokens=False)
print(len(t), "tokens;", len(txt), "chars")
print(txt[:1500].replace("\n","⏎ "))
print("....")
n=len(txt); print(txt[int(n*0.55):int(n*0.55)+1500].replace("\n","⏎ "))
