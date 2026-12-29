"""Smoke-test a wheel with only the Python standard library installed."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from importlib.metadata import version

import pairax_bpe as p

assert version("pairax-bpe") == p.__version__
sample = "integrity!42 路径规格"
cases = {
    "cl100k_base": [396, 68312, 0, 2983, 9085, 115, 107, 67669, 75486, 35083],
    "o200k_base": [69966, 536, 0, 4689, 89033, 107, 62980, 173277],
}
check = TestCase()
with TemporaryDirectory() as root, patch.dict(os.environ, {"PAIRAX_CACHE_DIR": root}):
    with check.assertRaises(ValueError):
        p.get_encoding("../missing")
    for name, ids in cases.items():
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected request")):
            with check.assertRaises(p.PairaxError):
                p.get_encoding(name, offline=True)
        with p.get_encoding(name) as tok:
            assert tok.cache_status == "built", tok.cache_status
            assert tok.encode_batch(["", sample]) == [[], ids]
            assert tok.decode(ids) == sample
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected request")):
            with p.get_encoding(name, cache_dir=root, offline=True) as tok:
                assert tok.cache_status == "mapped"
                assert tok.encode(sample) == ids
            source = next(Path(root).glob(name + "-*.json"))
            source.write_bytes(b"invalid")
            with check.assertRaises(p.PairaxError):
                p.get_encoding(name, offline=True)
        with patch("urllib.request.urlopen") as fetch:
            fetch.return_value.__enter__.return_value.read.return_value = b"invalid ranks"
            with check.assertRaisesRegex(p.PairaxError, "checksum"):
                p.get_encoding(name)
            assert source.read_bytes() == b"invalid"
        print(name, "PASS", flush=True)
