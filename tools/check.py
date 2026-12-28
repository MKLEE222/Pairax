"""Run against an installed wheel, or set PYTHONPATH=python after cargo build."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import statistics
import sys
import tempfile
import time
import tiktoken
from pairax_bpe import Tokenizer

if not __debug__ or len(sys.argv) != 3:
    sys.exit("usage: python tools/check.py cl.json o.json (assertions required)")

for name, path in zip(("cl100k_base", "o200k_base"), sys.argv[1:]):
    reference = tiktoken.get_encoding(name)
    rng = random.Random(729)
    units = ["a", "an", "'re", "  ", "\t", "\r\n", "0000", "路径", "规格",
             "한글", "中文", "€", "🚀", "е", "ا", "ی", "！", "e\u0301", "42", "{}"]
    docs = ["integrity!42 路径规格", "", " ای", "&Правка", "a"*512, " "*2048]
    docs += ["".join(rng.choices(units, k=rng.randrange(1, 56))) for _ in range(1000)]
    expected = [reference.encode_ordinary(x) for x in docs]
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)/"model.pairax"
        for state in ("built", "mapped", "shared"):
            timings = []
            for _ in range(5):
                if state == "built":
                    cache.unlink(missing_ok=True)
                if state == "shared":
                    parent = Tokenizer.from_cache(cache)
                start = time.perf_counter_ns()
                tok = parent.fork() if state == "shared" else Tokenizer(path, cache_path=cache)
                opened = time.perf_counter_ns()
                first = tok.encode(docs[0])
                end = time.perf_counter_ns()
                timings.append(((opened-start)/1e6, (end-opened)/1e3))
                assert tok.cache_status == state, (tok.cache_status, tok.cache_error)
                assert first == expected[0], first
                if state == "shared":
                    parent.close()
                tok.close()
            print(name, state, "median open ms / first us",
                  *(round(statistics.median(v), 3) for v in zip(*timings)), flush=True)
        with Tokenizer(path) as plain, Tokenizer.from_cache(cache) as mapped:
            for t in (plain, mapped):
                for i, (x, y) in enumerate(zip(docs, expected)):
                    got = t.encode(x)
                    assert got == y and t.decode(got) == x, (name, i, x, y, got)
            workers = [mapped.fork() for _ in range(4)]
        def run(i):
            with workers[i] as worker:
                assert worker.encode_batch(docs[i::4], reset=False) == expected[i::4]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(run, range(4)))
        print(name, len(docs), "ordinary cases passed")
