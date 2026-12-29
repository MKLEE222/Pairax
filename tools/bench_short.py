"""Offline, paired single-thread encode benchmark. Prepare both models first."""
import csv
import os
import random
import statistics
import sys
from time import perf_counter_ns
import tiktoken
import pairax_bpe as p

bridge = p._short_encode
assert bridge and __debug__
rng = random.Random(20261229)
rows = []
for name in ("cl100k_base", "o200k_base"):
    ref = tiktoken.get_encoding(name)
    from contextlib import ExitStack
    from unittest.mock import patch
    with ExitStack() as stack:
        arms = {"tiktoken": ref.encode_ordinary}
        for backend in ("auto", "adaptive", "bridge", "pyo3", "ctypes"):
            with patch.dict(os.environ, PAIRAX_BACKEND=backend):
                tok = stack.enter_context(p.get_encoding(name, offline=True))
                assert tok.backend == ("native" if backend == "auto" else backend)
                arms[backend] = tok.encode
        for kind, texts, loops in [
            ("tiny", ["hello", "hi", ".", "42", "ok", "A", "yes", "no"], 2000),
            ("ascii", [f"Find document #{i} now." for i in range(128)], 80),
            ("mixed", [f"查询{i}条记录 🚀 café" for i in range(128)], 80),
            *[(f"{n}B-var", ["".join(rng.choices("aXyZ279, .#", k=n)) for _ in range(24)], 15)
              for n in (64, 128, 255, 257, 512, 1024)],
            ("256B", [f"{i:04}" + " test " * 42 for i in range(32)], 50),
            ("1KiB", [f"{i:04}" + " test " * 170 for i in range(32)], 16),
        ]:
            expected = [ref.encode_ordinary(x) for x in texts]
            times = {k: [] for k in arms}
            for r in range(10):
                order = list(times)
                rng.shuffle(order)
                for arm in order:
                    fn = arms[arm]
                    assert [fn(x) for x in texts] == expected
                    start = perf_counter_ns()
                    for _ in range(loops):
                        for text in texts:
                            fn(text)
                    ns = (perf_counter_ns() - start) / (loops * len(texts))
                    rows.append((name, kind, r, arm, ns))
                    if r:
                        times[arm].append(ns)
            print(name, kind, {a: round(statistics.median(t)) for a,t in times.items()}, flush=True)
with open(sys.argv[1], "x", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(("encoding", "case", "round", "arm", "ns_per_call"))
    writer.writerows(rows)
