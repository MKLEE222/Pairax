"""Offline, paired single-thread encode benchmark. Prepare both models first."""
from _pairax_rust import Encoder
from pathlib import Path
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
    native = Encoder(next(Path(os.environ["PAIRAX_CACHE_DIR"]).glob(name+"-*.json")))
    ref = tiktoken.get_encoding(name)
    with p.Tokenizer(next(Path(os.environ["PAIRAX_CACHE_DIR"]).glob(name+"-*.json")), lib_path=os.environ["PAIRAX_BPE_LIB"], cache_path="auto") as tok:
        print(tok.library_path)
        for kind, texts, loops in [
            ("tiny", ["hello", "hi", ".", "42", "ok", "A", "yes", "no"], 2000),
            ("ascii", [f"Find document #{i} now." for i in range(128)], 80),
            ("mixed", [f"查询{i}条记录 🚀 café" for i in range(128)], 80),
            ("256B", [f"{i:04}" + " test " * 42 for i in range(32)], 50),
            ("1KiB", [f"{i:04}" + " test " * 170 for i in range(32)], 16),
        ]:
            expected = [ref.encode_ordinary(x) for x in texts]
            times = {k: [] for k in ("pyo3", "bridge", "tiktoken")}
            for r in range(10):
                order = list(times)
                rng.shuffle(order)
                for arm in order:
                    # Same request order within each arm.
                    fn = ref.encode_ordinary if arm == "tiktoken" else native.encode if arm == "pyo3" else tok.encode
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
    native.close()
with open(sys.argv[1], "x", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(("encoding", "case", "round", "arm", "ns_per_call"))
    writer.writerows(rows)
