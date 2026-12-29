"""Exercise the installed short bridge with local, previously prepared models."""
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
import random
import pairax_bpe as p

assert __debug__ and p._short_encode
check = TestCase()
rng = random.Random(729)
texts = ["", "hello", "\0a\0", "中文", "👩‍💻", "e\u0301", " " * 4096]
for unit in ["a", "é", "中", "🚀"]:
    texts.extend(unit * (n // len(unit.encode())) + "." * (n % len(unit.encode()))
                 for n in (254, 255, 256, 257, 258))
texts.extend("".join(rng.choices("あ한🚀中aбا\0 \t\n123!", k=rng.randrange(120)))
             for _ in range(1000))
for name in ("cl100k_base", "o200k_base"):
    with p.get_encoding(name, offline=True) as tok, tok.fork() as control:
        for reset in (True, False):
            expected = [control.encode_bytes(x.encode(), reset=reset) for x in texts]
            assert [tok.encode(x, reset=reset) for x in texts] == expected
        with ThreadPoolExecutor(4) as pool:
            assert list(pool.map(tok.encode, texts)) == expected
        with check.assertRaises(UnicodeEncodeError):
            tok.encode("\ud800")
        with check.assertRaises(TypeError):
            tok.encode(b"x")
        tok.close()
        with check.assertRaises(p.PairaxError):
            tok.encode("a")
        assert control.encode("hello") == expected[1]
        print(name, len(texts), "reset/warm/shared PASS")
