"""Run with prepared named caches against an installed wheel."""
import ctypes as c
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import os
import pairax_bpe as p

assert __debug__
check = TestCase()
texts = ["", "hi", "中文\x00", "🚀"*70, " a"*1000]
raw = b"".join(x.encode() for x in texts)
cuts = list(accumulate((len(t.encode()) for t in texts), initial=0))
for name in ("cl100k_base", "o200k_base"):
    with patch.dict(os.environ, PAIRAX_BACKEND="ctypes"):
        with p.get_encoding(name, offline=True) as ref:
            expected = [ref.encode(x) for x in texts]
    flat = sum(expected, [])
    pos = list(accumulate(map(len, expected), initial=0))
    with p.get_encoding(name, offline=True) as t:
        assert t.backend == "native", t.backend
        print(name, t.library_path)
        assert t.encode_batch([]) == []
        assert t.encode_batch(texts, workers=2) == expected
        assert t.encode_batch(texts, reset=False) == expected
        assert t.encode_bytes(bytearray(raw[:2])) == expected[1]
        ids = (c.c_uint32 * len(raw))()
        offsets = (c.c_size_t * len(cuts))()
        n = t.encode_into(texts[-1].encode(), ids)
        assert list(ids[:n]) == expected[-1]
        with check.assertRaises(p.PairaxError):
            t.encode_into(b"hello", (c.c_uint32 * 0)())
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"m.pairax"
            t.save_cache(path)
            with p.Tokenizer.from_cache(path) as copy:
                assert copy.encode_batch(texts) == expected
        with t.fork() as child, t.pool(2) as pool:
            t.close()
            assert child.encode_batch(texts) == pool.encode_batch(texts) == expected
            assert pool.encode_packed(raw, cuts, output="list") == expected
            assert pool.encode_into(raw, cuts, ids, offsets) == len(flat)
            assert list(ids[:len(flat)]) == flat and list(offsets) == pos
            with check.assertRaises(p.PairaxError):
                pool.encode_packed("中".encode(), [0,1,3])
            for mode in ("buffer", "numpy"):
                if mode == "numpy":
                    try:
                        import numpy
                    except ImportError:
                        continue
                for obj in (child, pool):
                    a,b = obj.encode_batch(texts, output=mode)
                    assert list(a) == flat and list(b) == pos
                a,b = pool.encode_packed(raw, cuts, output=mode)
                assert list(a) == flat and list(b) == pos
            with ThreadPoolExecutor(4) as ex:
                futures = [ex.submit(child.encode, texts[-1]) for _ in range(24)]
                child.close()
                for f in futures:
                    try:
                        assert f.result(timeout=5) == expected[-1]
                    except p.PairaxError as e:
                        assert "closed" in str(e)
    print(name, "owned PASS")
