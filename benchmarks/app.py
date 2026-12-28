"""Run with python benchmarks/app.py CORPUS_ROOT EMPTY_OUTPUT_DIR."""
import csv, hashlib, json, os, sys, subprocess, time, statistics, platform
from pathlib import Path
import numpy as np
import psutil, pairax_bpe, tiktoken, tokenizers
from time import perf_counter_ns as now

root, dest = map(Path,sys.argv[1:3])
if not __debug__:
    sys.exit("assertions required")
os.environ["TOKENIZERS_PARALLELISM"]="false"
rows=list(csv.DictReader((root/"cd1.tsv").open(encoding="utf8"),delimiter="\t"))
raw=[(root/"cd1"/r["file"]).read_bytes() for r in rows]
assert len(rows)==24 and all(hashlib.sha256(x).hexdigest()==r["sha256"] for x,r in zip(raw,rows))
docs=[x.decode() for x in raw]
def path(v):
    return str(root/"models"/(v+"_base.tokenizer.json"))

def startup(v,arm):
    proc=psutil.Process()
    model=path(v)
    rss=proc.memory_info().rss
    start=now()
    if arm=="hf":
        t=tokenizers.Tokenizer.from_file(model)
        encode=lambda x:t.encode(x,add_special_tokens=False).ids
    elif arm=="openai":
        t=tiktoken.get_encoding(v+"_base")
        encode=t.encode_ordinary
    else:
        t=(pairax_bpe.Tokenizer(model) if arm=="json" else
           pairax_bpe.Tokenizer.from_cache(dest/(v+".pairax")))
        encode=t.encode
    loaded=now()
    y=encode(docs[0])
    first=now()
    resident=proc.memory_info().rss
    for x in docs: encode(x)
    after=proc.memory_info().rss
    assert y==tiktoken.get_encoding(v+"_base").encode_ordinary(docs[0])
    print(json.dumps([v,arm,(loaded-start)/1e6,(first-loaded)/1e6,(resident-rss)/2**20,(after-rss)/2**20]))
if len(sys.argv)>3:
    startup(*sys.argv[3:])
    sys.exit()

dest.mkdir(parents=True,exist_ok=False)
(dest/"manifest.tsv").write_bytes((root/"cd1.tsv").read_bytes())
meta=dict(system=platform.platform(),python=sys.version,cpu=platform.processor(),
          pairax=pairax_bpe.__version__,openai=tiktoken.__version__,hf=tokenizers.__version__,
          model_sha256={v:hashlib.sha256(Path(path(v)).read_bytes()).hexdigest() for v in ["cl100k","o200k"]})
(dest/"env.json").write_text(json.dumps(meta,indent=2))
with (dest/"startup.csv").open("w",newline="") as sf,(dest/"runs.csv").open("w",newline="") as rf:
    sw=csv.writer(sf)
    sw.writerow(["model","arm","load_ms","first_ms","rss_first_delta_MiB","rss_panel_delta_MiB"])
    w=csv.writer(rf)
    w.writerow(["model","panel","arm","round","wall_ns","cpu_ns"])
    for v in ["cl100k","o200k"]:
        model=path(v)
        pairax_bpe.Tokenizer(model,cache_path=dest/(v+".pairax")).close()
        for i in range(3):
            for a in ["mapped","json","openai","hf"]:
                sw.writerow(json.loads(subprocess.check_output([sys.executable,*sys.argv,v,a],text=True)))
            sf.flush()
        p=pairax_bpe.Tokenizer.from_cache(dest/(v+".pairax"))
        t=tiktoken.get_encoding(v+"_base")
        h=tokenizers.Tokenizer.from_file(model)
        gold=[t.encode_ordinary(x) for x in docs]
        data=b"".join(raw)
        cuts=np.cumsum([0]+list(map(len,raw)),dtype=np.uintp)
        ids=np.empty(len(data),dtype=np.uint32)
        pos=np.empty(len(cuts),dtype=np.uintp)
        def run(group,arms,n,check):
            names=list(arms)
            for f in arms.values(): check(f())
            for r in range(n):
                for i in range(len(names)):
                    name=names[(i+r)%len(names)]
                    f=arms[name]
                    cpu=time.process_time_ns()
                    start=now()
                    f()
                    end=now()
                    w.writerow([v,group,name,r,end-start,time.process_time_ns()-cpu])
            rf.flush()
            print(v,group,flush=True)
        def lists(x): assert x==gold
        def flat(x):
            a,b=x
            assert [a[i:j].tolist() for i,j in zip(b,b[1:])]==gold
        def into(n):
            assert n==pos[-1]
            flat((ids[:n],pos))
        run("list",dict(pairax=lambda:p.encode_batch(docs),openai=lambda:[t.encode_ordinary(x) for x in docs],
                        hf=lambda:[h.encode(x,add_special_tokens=False).ids for x in docs]),18,lists)
        def oa():
            arrays=[t.encode_to_numpy(x,disallowed_special=()) for x in docs]
            return np.concatenate(arrays),np.cumsum([0]+list(map(len,arrays)),dtype=np.uintp)
        run("numpy",dict(pairax=lambda:p.encode_batch(docs,output="numpy"),openai=oa),30,flat)
        pools={}
        for n in (1,2,4,8,16):
            pools[n]=p.pool(n)
        run("pool",{str(n):lambda q=q:q.encode_into(data,cuts,ids,pos) for n,q in pools.items()},100,into)
        for q in pools.values(): q.close()
        p.close()
        del q,pools,p,t,h
