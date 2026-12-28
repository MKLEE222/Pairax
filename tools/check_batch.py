"""Check batch layouts and report local end-to-end medians with Python overhead."""
import sys
import statistics
import time
import tempfile
from pathlib import Path
import tiktoken
from pairax_bpe import Tokenizer

if len(sys.argv) != 3 or not __debug__:
    sys.exit("python tools/check_batch.py cl.json o.json")
for name, model in zip(("cl100k_base", "o200k_base"), sys.argv[1:]):
    ref = tiktoken.get_encoding(name)
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)/"test.pairax"
        Tokenizer(model, cache_path=cache).close()
        with Tokenizer.from_cache(cache) as tok:
            print(name, Path(tok.library_path).name)
            samples = ["", "a", "Hello\x00world", "路径规格", "한글", "👩‍🚀", " ای", "&Правка", "e\u0301", " "*513]
            for docs in [[], [""], [""]*10, samples, samples*9, ["", "a"*8192]+samples*3,
                         samples*3+["中"*1024, "", ""]]:
                expected = [ref.encode_ordinary(x) for x in docs]
                for w in (1, 2, 4, 8):
                    assert tok.encode_batch(docs, workers=w) == expected
                    for mode in ("buffer", "numpy"):
                        ids, pos = tok.encode_batch(docs, workers=w, output=mode)
                        assert len(pos) == len(docs)+1 and pos[0] == 0 and pos[-1] == len(ids)
                        assert [ids[a:b].tolist() for a,b in zip(pos,pos[1:])] == expected
                assert tok.encode_batch(docs, reset=False) == expected
            for kwargs in [dict(workers=0), dict(workers=2,reset=False), dict(output="unknown")]:
                try:
                    tok.encode_batch(samples, **kwargs)
                except ValueError:
                    continue
                raise AssertionError(kwargs)
            for size, repeat in [(8, 1), (512, 32), (512, 180)]:
                docs = [("Hello, world! 路径规格 12345. "+str(i))*repeat for i in range(size)]
                methods = [("loop",lambda: [tok.encode(x) for x in docs]),
                           ("list",lambda: tok.encode_batch(docs)),
                           ("buf1",lambda: tok.encode_batch(docs,output="buffer")),
                           ("buf4",lambda: tok.encode_batch(docs,output="buffer",workers=4))]
                assert methods[0][1]() == tok.encode_batch(docs, workers=4)
                times = {k:[] for k,_ in methods}
                for r in range(13):
                    for k,fn in methods[r%4:]+methods[:r%4]:
                        start = time.perf_counter_ns()
                        fn()
                        if r:
                            times[k].append((time.perf_counter_ns()-start)/1e6)
                print(size, sum(len(d.encode()) for d in docs), "bytes ms",
                      {k:round(statistics.median(v),4) for k,v in times.items()})
        assert [ids[a:b].tolist() for a,b in zip(pos,pos[1:])] == expected

