"""Test pooled encoding and rotate timed methods after warmup."""
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter_ns as clock
import sys
import tiktoken
from pairax_bpe import Tokenizer, PairaxError

if len(sys.argv) != 3 or not __debug__:
    sys.exit("python tools/check_pool.py cl.json o.json")
for name, path in zip(("cl100k_base","o200k_base"), sys.argv[1:]):
    ref = tiktoken.get_encoding(name)
    with Tokenizer(path) as parent:
        pool = parent.pool(4)
        base = parent.fork()
    with base, pool:
        print(name, pool.workers, flush=True)
        cases = ["", "a", "路径规格", "a\x00b", "한글🚀", " ای", "e\u0301"]
        docs = cases * 9000
        expected = [ref.encode_ordinary(x) for x in cases]*9000
        assert pool.encode_batch(docs) == expected
        assert pool.encode_batch([]) == []
        assert pool.encode_batch(["",""]) == [[],[]]
        try:
            pool.encode_batch([None])
        except TypeError:
            pass
        else:
            raise AssertionError()
        with ThreadPoolExecutor(3) as ex:
            assert all(x == expected[:7] for x in ex.map(pool.encode_batch, [cases]*12))
        for k,r in [(8,1),(512,32),(512,180)]:
            texts = [("Hello, world! 路径规格 12345. "+str(i))*r for i in range(k)]
            gold = base.encode_batch(texts)
            for mode in ("buffer","numpy"):
                ids, pos = pool.encode_batch(texts,output=mode)
                assert [ids[a:b].tolist() for a,b in zip(pos,pos[1:])] == gold
            methods = [lambda:base.encode_batch(texts, output="buffer"),
                       lambda:base.encode_batch(texts, output="buffer",workers=4),
                       lambda:pool.encode_batch(texts,output="buffer")]
            timings = [[],[],[]]
            for i in range(18):
                for j in range(3):
                    idx = (i+j)%3
                    start = clock()
                    methods[idx]()
                    if i >= 3:
                        timings[idx].append((clock()-start)/1e6)
            print(sum(len(x.encode()) for x in texts), "bytes (ms) single scoped pool",
                  *(round(median(v),5) for v in timings), flush=True)
    assert [ids[a:b].tolist() for a,b in zip(pos,pos[1:])] == gold
    pool.close()
    try:
        pool.encode_batch(cases)
    except PairaxError:
        pass
    else:
        raise AssertionError()
