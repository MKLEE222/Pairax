"""Materialize ordinary BPE from pinned public rank files on first use."""
import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.request

from . import PairaxError

# Rank digests and scanner patterns correspond to tiktoken 0.12.0.
# The second digest pins the deterministic JSON consumed by the Rust loader.
_MODELS = {
    "cl100k_base": (
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
        "fedaaf4455800f950bc4c38cd87bbe61f6b233d459e53d14d10142767bddc007",
        "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}++|\\p{N}{1,3}+| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*+|\\s++$|\\s*[\\r\\n]|\\s+(?!\\S)|\\s",
    ),
    "o200k_base": (
        "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
        "bb42102673a3eeb065e577f99e2556b0d1efb530585f10b01ca93ef001950b57",
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    ),
}


def _convert(raw, pattern):
    ranks = {}
    for line in raw.splitlines():
        token, rank = line.split()
        ranks[base64.b64decode(token, validate=True)] = int(rank)
    visible = [*range(33,127), *range(161,173), *range(174,256)]
    alphabet = {i: chr(i) for i in visible}
    for i in range(256):
        if i not in alphabet:
            alphabet[i] = chr(256 + len(alphabet) - len(visible))
    names = {key: ''.join(alphabet[b] for b in key) for key in ranks}
    vocab, merges = {}, []
    for key, rank in sorted(ranks.items(), key=lambda x: x[1]):
        if rank != len(vocab):
            raise ValueError("Non-dense rank table")
        vocab[names[key]] = rank
        for i in range(1, len(key)):
            a, b = key[:i], key[i:]
            if a in names and b in names and max(ranks[a], ranks[b]) < rank:
                merges.append([names[a], names[b]])
    doc = {"pre_tokenizer": {"type":"Split","pattern":{"Regex":pattern}},
           "model":{"type":"BPE","vocab":vocab,"merges":merges}}
    return json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()


def _cache_root():
    if os.environ.get("PAIRAX_CACHE_DIR"):
        return Path(os.environ["PAIRAX_CACHE_DIR"])
    home = os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME")
    return (Path(home) if home else Path.home() / ".cache") / "pairax"


def _download(name, digest):
    url = f"https://openaipublic.blob.core.windows.net/encodings/{name}.tiktoken"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            raw = response.read(5_000_000)
    except OSError as exc:
        raise PairaxError(f"Cannot download {name} from {url}. Check connectivity or "
                          f"copy a prepared cache for offline use. {exc}") from exc
    if hashlib.sha256(raw).hexdigest() != digest:
        raise PairaxError(f"Rank checksum mismatch for {name}")
    return raw


def prepare(name, cache_dir, offline):
    if name not in _MODELS:
        raise ValueError("Expected cl100k_base or o200k_base")
    digest, expected, pattern = _MODELS[name]
    root = _cache_root() if cache_dir is None else Path(cache_dir)
    path = root / f"{name}-{expected[:16]}.json"
    try:
        if hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            return path
    except FileNotFoundError:
        pass
    if offline:
        raise PairaxError(f"Offline cache missing or invalid: {path}. "
                          "Run get_encoding once with network access.")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = _convert(_download(name, digest), pattern)
    if hashlib.sha256(data).hexdigest() != expected:
        raise PairaxError(f"Model checksum mismatch for {name}")
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.close()
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)
    return path
