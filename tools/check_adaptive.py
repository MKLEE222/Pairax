"""Installed-wheel dispatch and cross-API state checks, both models offline."""
import os
from unittest.mock import patch
from unittest import TestCase
from concurrent.futures import ThreadPoolExecutor
import pairax_bpe as p

assert __debug__ and p._rust_encode and p._short_encode
test = TestCase()
os.environ["PAIRAX_BACKEND"] = "adaptive"
for name in ("cl100k_base", "o200k_base"):
    texts = ["", "a\0b", "🚀"*64, "中"*86, "x"*257, "λ"*8192]
    with p.get_encoding(name, offline=True) as base:
        assert base.backend == "adaptive"
        expected = [base.encode_bytes(t.encode()) for t in texts]
        with patch.object(base, "_long", wraps=base._long) as rust:
            assert [base.encode(t) for t in texts] == expected
            assert [item.args[3] for item in rust.call_args_list] == texts[3:]
        with base.pool(2) as pool:
            assert pool.encode_batch(texts) == expected
        for mode in ("ctypes", "bridge", "pyo3", "native", "auto"):
            with patch.dict(os.environ, PAIRAX_BACKEND=mode):
                with p.get_encoding(name, offline=True) as tok:
                    assert tok.backend == ("native" if mode == "auto" else mode)
                    assert [tok.encode(t, reset=False) for t in texts] == expected
                    assert tok.encode_batch(texts, reset=False) == expected
                    assert [tok.decode(v) for v in expected] == texts
                    with ThreadPoolExecutor(4) as pool:
                        assert list(pool.map(tok.encode, texts*4)) == expected*4
                    with tok.fork() as child:
                        assert child.backend == tok.backend
                        tok.close()
                        assert child.encode(texts[-1]) == expected[-1]
                    with test.assertRaises(p.PairaxError):
                        tok.encode(texts[-1])
        for c, r, mode in [(None, None, "ctypes"), (None, p._rust_encode, "pyo3"),
                           (p._short_encode, None, "bridge")]:
            with patch.dict(os.environ, PAIRAX_BACKEND="auto"), patch.object(p, "_native_module", return_value=None), patch.multiple(p, _short_encode=c, _rust_encode=r):
                with p.get_encoding(name, offline=True) as tok:
                    assert tok.backend == mode
                    assert [tok.encode(t) for t in texts] == expected
        with patch.dict(os.environ, PAIRAX_BACKEND="invalid"):
            with test.assertRaises(p.PairaxError):
                p.get_encoding(name, offline=True)
        print(name, base.library_path, "adaptive PASS")
