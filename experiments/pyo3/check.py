from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import os
import tiktoken
import pairax_bpe as p
from _pairax_rust import Encoder

rng = random.Random(901)
texts = ["", "a\0b", "e\u0301", "👨‍👩‍👧", " " * 4096]
texts += ["x" * n for n in (64,128,255,256,257,512,1024)]
texts += ["".join(rng.choices("a中あ한\t\n{}•١٢٣٤5 🚀", k=rng.randrange(250))) for _ in range(1000)]
for name in ("cl100k_base", "o200k_base"):
    path = next(Path(os.environ["PAIRAX_CACHE_DIR"]).glob(name+"-*.json"))
    ref = tiktoken.get_encoding(name)
    expected = [ref.encode_ordinary(t) for t in texts]
    enc = Encoder(path)
    with p.Tokenizer(next(Path(os.environ["PAIRAX_CACHE_DIR"]).glob(name+"-*.json")), lib_path=os.environ["PAIRAX_BPE_LIB"], cache_path="auto") as c:
        for reset in (True, False):
            assert [enc.encode(x, reset=reset) for x in texts] == expected == [c.encode(x, reset=reset) for x in texts]
        with ThreadPoolExecutor(4) as pool:
            assert list(pool.map(enc.encode, texts)) == expected
    enc.close()
    try:
        enc.encode("test")
    except RuntimeError:
        pass
    else:
        raise AssertionError("closed encoder")
    print(name, len(texts), "PASS")
