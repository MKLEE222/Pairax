"""Short requests and fresh-process pool memory, using the same CD1 corpus."""
from pathlib import Path
import sys,subprocess,psutil,time,csv
import pairax_bpe,tiktoken,tokenizers
root,d=map(Path,sys.argv[1:3])
if not __debug__: raise RuntimeError("enable assertions")
rows=list(csv.DictReader((d/"manifest.tsv").open(encoding="utf8"),delimiter="\t"))
data=[(root/"cd1"/r["file"]).read_bytes() for r in rows]
if len(sys.argv)>3:
    v,n=sys.argv[3:]
    proc=psutil.Process()
    def rss():return proc.memory_info().rss/2**20
    before=rss()
    with pairax_bpe.Tokenizer.from_cache(d/(v+".pairax")) as t:
        loaded=rss()
        start=time.perf_counter_ns()
        with t.pool(int(n)) as p:
            ms=(time.perf_counter_ns()-start)/1e6
            idle=rss()
            docs=[x.decode() for x in data]
            for _ in range(4): p.encode_batch(docs,output="buffer")
            print(v,n,p.workers,ms,loaded-before,idle-loaded,rss()-before,sep=",")
    sys.exit()
with (d/"memory.csv").open("x") as f,(d/"short.csv").open("x",newline="") as g:
    print("model,n,actual,pool_ms,model_delta_MiB,pool_delta_MiB,total_delta_MiB",file=f)
    w=csv.writer(g)
    w.writerow(["model","round","arm","ns"])
    for v in ["cl100k","o200k"]:
        for n in [1,2,4,8,16]:
            f.write(subprocess.check_output([sys.executable,*sys.argv,v,str(n)],text=True))
        p=pairax_bpe.Tokenizer.from_cache(d/(v+".pairax"))
        t=tiktoken.get_encoding(v+"_base")
        h=tokenizers.Tokenizer.from_file(str(root/"models"/(v+"_base.tokenizer.json")))
        arms=[p.encode,t.encode_ordinary,lambda x:h.encode(x,add_special_tokens=False).ids]
        for i in range(1200):
            b=data[i%24]
            start=(i//24)*100
            x=b[start:start+128].decode(errors="ignore")
            gold=None
            for j in range(3):
                k=(i+j)%3
                a=time.perf_counter_ns()
                y=arms[k](x)
                ns=time.perf_counter_ns()-a
                if gold is None: gold=y
                assert gold==y
                w.writerow([v,i,["pairax","openai","hf"][k],ns])
        p.close()
