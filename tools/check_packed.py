"""Check packed batches against ordinary IDs and compare ready input paths."""
import sys
import os
import csv
import time
import statistics
import tiktoken
import numpy as np
from pairax_bpe import PairaxError, Tokenizer

if len(sys.argv) != 3 or not __debug__:
    sys.exit("python tools/check_packed.py cl.json o.json")
for name,path in zip(("cl100k_base","o200k_base"),sys.argv[1:]):
    ref = tiktoken.get_encoding(name)
    with Tokenizer(path) as tok, tok.pool(4) as pool:
        ids = np.full(10, 11, dtype=np.uint32)
        pos = np.full(4, 22, dtype=np.uintp)
        for data,cuts,dst,ends in [
            ("中".encode(),[0,1,3],ids,pos), (b"a",[0,1,0],ids,pos),
            (b"abc",[0,3],ids[:2],pos), (b"abc",[0,3],ids,pos[:1]),
            (b"abc",[0,3],ids[::2],pos), (b"abc",[0,3],ids,ids.view(np.uintp)),
            (b"abc",[0,3],ids.view(np.float32),pos), (b"abc",[0,2],ids,pos),
            (b"abc",[],ids,pos), (b"\xff",[0,1],ids,pos),
            (ids.view("B")[:3],[0,3],ids,pos), (b"abc",[0,-1,3],ids,pos)]:
            try:
                pool.encode_into(data,cuts,dst,ends)
            except (ValueError,TypeError,BufferError,PairaxError):
                pass
            else:
                raise AssertionError(cuts)
            assert (ids==11).all() and (pos==22).all()
        cases = ["", "abc\x00", "路径规格", "👩‍🚀", " ای", "한글", "e\u0301", ""]
        for docs in [[], [""], cases, cases*5000] + [
            [("Hello, world! 路径规格 12345. "+str(i))*r for i in range(k)]
            for k,r in [(8,1),(512,32),(512,180)]]:
            parts = [d.encode() for d in docs]
            data = b"".join(parts)
            cuts = np.cumsum([0]+list(map(len,parts)), dtype=np.uintp)
            gold = [ref.encode_ordinary(x) for x in docs]
            assert pool.encode_packed(data,cuts,output="list")==gold
            ids = np.empty(len(data),dtype=np.uint32)
            pos = np.empty(len(cuts),dtype=np.uintp)
            for src in [data, bytearray(data), memoryview(data)]:
                used = pool.encode_into(src,cuts,ids,pos)
                assert pos[0]==0 and pos[-1]==used
                assert [ids[a:b].tolist() for a,b in zip(pos,pos[1:])] == gold
            x,y=pool.encode_packed(data,cuts.tolist(),output="numpy")
            assert np.array_equal(x,ids[:used]) and np.array_equal(y,pos)
            if len(docs) in (8,512) and len(data)>=280:
                fns=[lambda:pool.encode_batch(docs,output="buffer"),
                     lambda:pool.encode_packed(data,cuts),
                     lambda:pool.encode_into(data,cuts,ids,pos)]
                times=[[],[],[]]
                for r in range(33):
                    for j in range(3):
                        k=(r+j)%3
                        t=time.perf_counter_ns()
                        fns[k]()
                        if r>=3:
                            times[k].append((time.perf_counter_ns()-t)/1e6)
                if os.getenv("PAIRAX_TIMING_CSV"):
                    with open(os.environ["PAIRAX_TIMING_CSV"], "a", newline="") as f:
                        writer = csv.writer(f)
                        if f.tell() == 0:
                            writer.writerow(["model","bytes","round","batch_ms","packed_ms","into_ms"])
                        for i, row in enumerate(zip(*times)):
                            writer.writerow([name,len(data),i+1,*row])
                print(name,len(data),"ms list-input packed into",
                      *(round(statistics.median(t),5) for t in times),flush=True)
        print(name,"passed")
