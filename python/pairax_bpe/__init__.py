"""Zero-dependency Python binding for the Pairax BPE exact tokenizer engine."""

from __future__ import annotations

import threading
from functools import wraps
import ctypes

def _locked(fn):
    @wraps(fn)
    def call(self, *args, **kwargs):
        with self._lock:
            if self._tok is None:
                raise PairaxError("tokenizer closed")
            return fn(self, *args, **kwargs)
    return call

import os
import pathlib
import unicodedata
from typing import List, Optional, Sequence

try:
    from ._short import encode_short as _short_encode
except ImportError:
    _short_encode = None

try:
    from ._adaptive import encode as _rust_encode
except ImportError:
    _rust_encode = None


def _native_module(lib_path):
    import importlib
    mode = os.environ.get("PAIRAX_BACKEND", "auto")
    if mode not in ("native", "auto"):
        return None
    if lib_path is not None or os.environ.get("PAIRAX_BPE_LIB"):
        if mode == "native":
            raise PairaxError("native backend cannot use an external library")
        return None
    variant = "v3" if "_v3." in _default_library_path().name else "generic"
    try:
        return importlib.import_module(f".{variant}._owned", __package__)
    except ImportError as exc:
        if mode == "native":
            raise PairaxError(f"native {variant} unavailable") from exc
        return None


def _call(fn, *args):
    try:
        return fn(*args)
    except RuntimeError as exc:
        raise PairaxError(str(exc)) from exc


def _backend():
    mode = os.environ.get("PAIRAX_BACKEND", "auto")
    if mode == "adaptive":
        if not (_short_encode and _rust_encode):
            raise PairaxError("adaptive requires both extensions")
        return mode
    if mode == "auto":
        if _rust_encode and _short_encode:
            return "adaptive"
        return "pyo3" if _rust_encode else "bridge" if _short_encode else "ctypes"
    if mode not in ("pyo3", "bridge", "ctypes"):
        raise PairaxError("PAIRAX_BACKEND must be auto, native, adaptive, pyo3, bridge or ctypes")
    if (mode == "pyo3" and not _rust_encode) or (mode == "bridge" and not _short_encode):
        raise PairaxError(f"Requested backend {mode} is unavailable")
    return mode


__all__ = ["PairaxTokenizer", "Tokenizer", "PairaxError", "get_encoding"]
__version__ = "1.0.0rc6"

_PATTERN_NAMES = {
    0: "cl100k",
    1: "o200k",
    2: "qwen2",
}


class PairaxError(RuntimeError):
    """Raised when Pairax BPE fails to load, encode, or decode."""


def _candidate_lib_names() -> tuple[str, ...]:
    if os.name == "nt":
        return ("pairax_bpe.dll", "libpairax_bpe.so", "libpairax_bpe.dylib")
    return ("libpairax_bpe.so", "libpairax_bpe.dylib", "pairax_bpe.dll")


def _default_library_path() -> pathlib.Path:
    pkg_dir = pathlib.Path(__file__).resolve().parent
    names = _candidate_lib_names()
    mode = os.environ.get("PAIRAX_CPU", "auto")
    if mode not in ("auto", "generic", "v3"):
        raise PairaxError("PAIRAX_CPU must be auto, generic or v3")
    if mode != "generic":
        fast = pkg_dir / ("pairax_bpe_v3.dll" if os.name == "nt" else "libpairax_bpe_v3.so")
        if fast.is_file():
            base = ctypes.CDLL(str(pkg_dir / names[0]))
            base.pairax_v3_supported.restype = ctypes.c_bool
            if base.pairax_v3_supported():
                return fast
        if mode == "v3":
            raise PairaxError("v3 library unavailable or unsupported by CPU")
    for name in names:
        bundled = pkg_dir / name
        if bundled.is_file():
            return bundled
    env_lib = os.environ.get("PAIRAX_BPE_LIB")
    if env_lib:
        return pathlib.Path(env_lib)
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "target" / "release" / "pairax_bpe.dll",
        repo_root / "target" / "x86_64-pc-windows-gnu" / "release" / "pairax_bpe.dll",
        repo_root / "target" / "release" / "libpairax_bpe.so",
        repo_root / "target" / "release" / "libpairax_bpe.dylib",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise PairaxError(
        "Pairax BPE shared library not found. Install the bundled wheel, build with "
        "`cargo build --release`, or set PAIRAX_BPE_LIB to pairax_bpe.dll / libpairax_bpe.so."
    )


def _bind_lib(path: pathlib.Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.pairax_last_error.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.pairax_last_error.restype = ctypes.c_size_t

    lib.pairax_clone.argtypes = [ctypes.c_void_p]
    lib.pairax_clone.restype = ctypes.c_void_p
    lib.pairax_cached_status.argtypes = []
    lib.pairax_cached_status.restype = ctypes.c_uint8
    lib.pairax_load.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.pairax_load.restype = ctypes.c_void_p
    lib.pairax_load_cache.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.pairax_load_cache.restype = ctypes.c_void_p
    lib.pairax_load_cached.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.pairax_load_cached.restype = ctypes.c_void_p
    lib.pairax_save_cache.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.pairax_save_cache.restype = ctypes.c_int
    lib.pairax_free.argtypes = [ctypes.c_void_p]
    lib.pairax_free.restype = None

    lib.pairax_scratch_new.argtypes = []
    lib.pairax_scratch_new.restype = ctypes.c_void_p
    lib.pairax_scratch_free.argtypes = [ctypes.c_void_p]
    lib.pairax_scratch_free.restype = None

    lib.pairax_vocab_size.argtypes = [ctypes.c_void_p]
    lib.pairax_vocab_size.restype = ctypes.c_size_t
    lib.pairax_pattern.argtypes = [ctypes.c_void_p]
    lib.pairax_pattern.restype = ctypes.c_uint32
    lib.pairax_requires_nfc.argtypes = [ctypes.c_void_p]
    lib.pairax_requires_nfc.restype = ctypes.c_uint32

    for fn in (lib.pairax_encode_reset, lib.pairax_encode_warm):
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        fn.restype = ctypes.c_ssize_t

    lib.pairax_decode.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.pairax_decode.restype = ctypes.c_ssize_t
    size = ctypes.c_size_t
    lib.pairax_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, size,
        ctypes.POINTER(size), size, ctypes.POINTER(ctypes.c_uint32),
        size, ctypes.POINTER(size), size, ctypes.c_uint8,
    ]
    lib.pairax_batch.restype = ctypes.c_ssize_t
    lib.pairax_pool_new.argtypes = [ctypes.c_void_p, size, ctypes.POINTER(size)]
    lib.pairax_pool_new.restype = ctypes.c_void_p
    lib.pairax_pool_free.argtypes = [ctypes.c_void_p]
    lib.pairax_pool_free.restype = None
    lib.pairax_pool_batch.argtypes = [ctypes.c_void_p] + lib.pairax_batch.argtypes[2:-2]
    lib.pairax_pool_batch.restype = ctypes.c_ssize_t
    lib.pairax_pool_packed.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + lib.pairax_pool_batch.argtypes[2:]
    lib.pairax_pool_packed.restype = ctypes.c_ssize_t
    return lib


def _read_last_error(lib: ctypes.CDLL) -> str:
    need = int(lib.pairax_last_error(None, 0))
    if need <= 0:
        return "unknown error"
    buf = ctypes.create_string_buffer(need)
    lib.pairax_last_error(buf, need)
    return buf.raw[:need].decode("utf-8", errors="replace")


class PairaxTokenizer:
    """One model and workspace per encoder, with an optional native owner."""

    _owned = None

    def _attach(self, owner, library, status, error):
        self._lock = threading.RLock()
        self._tok = self._owned = owner
        self._backend = "native"
        self.library_path = library
        self.cache_status, self.cache_error = status, error
        self._vocab_size, self._pattern, self._requires_nfc = owner.info()
        self._lib = None


    def __init__(
        self,
        model_path: str | os.PathLike[str],
        lib_path: Optional[str | os.PathLike[str]] = None,
        *,
        cache_path: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        module = _native_module(lib_path)
        if module:
            cache = cache_path
            if cache is not None and os.fspath(cache) == "auto":
                cache = os.fspath(model_path) + ".pairax"
            owner, status, error = _call(module.Encoder.open, model_path, cache, False)
            self._attach(owner, module.__file__, status, error)
            return
        lib = _bind_lib(pathlib.Path(lib_path) if lib_path else _default_library_path())
        raw_path = os.fspath(model_path).encode("utf-8")
        if cache_path is not None:
            resolved_cache = (
                f"{os.fspath(model_path)}.pairax"
                if os.fspath(cache_path) == "auto"
                else os.fspath(cache_path)
            )
            raw_cache = resolved_cache.encode("utf-8")
            tok_ptr = lib.pairax_load_cached(raw_path, len(raw_path), raw_cache, len(raw_cache))
        else:
            tok_ptr = lib.pairax_load(raw_path, len(raw_path))
        if not tok_ptr:
            err = _read_last_error(lib)
            raise PairaxError(f"pairax_load failed for '{model_path}': {err}")
        self.cache_status = ("json" if cache_path is None else
                             ("unknown", "built", "mapped", "memory_only")[lib.pairax_cached_status()])
        self.cache_error = _read_last_error(lib) if self.cache_status == "memory_only" else None
        self._init_from_handle(lib, tok_ptr)

    def _init_from_handle(self, lib: ctypes.CDLL, tok_ptr: int, backend=None) -> None:
        self._lock = threading.RLock()
        if not hasattr(self, "cache_status"):
            self.cache_status, self.cache_error = "mapped", None
        self._lib = lib
        self.library_path = str(lib._name)
        self._tok = tok_ptr
        self._scr = self._lib.pairax_scratch_new()
        if not self._scr:
            self._lib.pairax_free(self._tok)
            self._tok = None
            raise PairaxError("pairax_scratch_new returned NULL")
        self._vocab_size = int(self._lib.pairax_vocab_size(self._tok))
        pat_code = int(self._lib.pairax_pattern(self._tok))
        self._pattern = _PATTERN_NAMES.get(pat_code, f"unknown({pat_code})")
        self._requires_nfc = bool(self._lib.pairax_requires_nfc(self._tok))
        self._out_buf = (ctypes.c_uint32 * 4096)()
        self._out_cap = 4096
        self._backend = backend or _backend()
        self._short = _short_encode if self._backend in ("adaptive", "bridge") else None
        self._long = _rust_encode if self._backend in ("adaptive", "pyo3") else None
        if self._backend != "ctypes":
            self._reset_addr = ctypes.cast(lib.pairax_encode_reset, ctypes.c_void_p).value
            self._warm_addr = ctypes.cast(lib.pairax_encode_warm, ctypes.c_void_p).value

    @classmethod
    def from_file(
        cls,
        model_path: str | os.PathLike[str],
        *,
        cache_path: Optional[str | os.PathLike[str]] = None,
        lib_path: Optional[str | os.PathLike[str]] = None,
    ) -> "PairaxTokenizer":
        return cls(model_path, lib_path=lib_path, cache_path=cache_path)

    @classmethod
    def from_cache(
        cls,
        cache_path: str | os.PathLike[str],
        *,
        lib_path: Optional[str | os.PathLike[str]] = None,
    ) -> "PairaxTokenizer":
        module = _native_module(lib_path)
        if module:
            obj = cls.__new__(cls)
            owner, status, error = _call(module.Encoder.open, cache_path, None, True)
            obj._attach(owner, module.__file__, status, error)
            return obj
        lib = _bind_lib(pathlib.Path(lib_path) if lib_path else _default_library_path())
        raw_cache = os.fspath(cache_path).encode("utf-8")
        tok_ptr = lib.pairax_load_cache(raw_cache, len(raw_cache))
        if not tok_ptr:
            err = _read_last_error(lib)
            raise PairaxError(f"pairax_load_cache failed for '{cache_path}': {err}")
        obj = cls.__new__(cls)
        obj._init_from_handle(lib, tok_ptr)
        return obj

    @_locked
    def save_cache(self, cache_path: str | os.PathLike[str]) -> None:
        raw_cache = os.fspath(cache_path).encode("utf-8")
        if self._owned is not None:
            return _call(self._owned.save, cache_path)
        rc = int(self._lib.pairax_save_cache(self._tok, raw_cache, len(raw_cache)))
        if rc != 0:
            err = _read_last_error(self._lib)
            raise PairaxError(f"pairax_save_cache failed for '{cache_path}': {err}")

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def pattern(self) -> str:
        return self._pattern

    @property
    def requires_nfc(self) -> bool:
        return self._requires_nfc

    def _ensure_out_buf(self, need: int) -> None:
        if need > self._out_cap:
            new_cap = self._out_cap
            while new_cap < need:
                new_cap *= 2
            self._out_buf = (ctypes.c_uint32 * new_cap)()
            self._out_cap = new_cap

    @_locked
    def encode_into(
        self,
        data: bytes | bytearray,
        out_buf: ctypes.Array[ctypes.c_uint32],
        *,
        reset: bool = True,
    ) -> int:
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("data must be bytes or bytearray")
        if not isinstance(out_buf, ctypes.Array) or out_buf._type_ is not ctypes.c_uint32:
            raise TypeError("out_buf must be a ctypes.c_uint32 array")
        n = len(data)
        if n == 0:
            return 0
        raw = bytes(data) if isinstance(data, bytearray) else data
        if self._owned is not None:
            ids = _call(self._owned.into, raw, bool(reset))
            if len(ids) > ctypes.sizeof(out_buf):
                raise PairaxError("Pairax encode_into failed with error code -2")
            ctypes.memmove(out_buf, ids, len(ids))
            return len(ids) // 4
        fn = self._lib.pairax_encode_reset if reset else self._lib.pairax_encode_warm
        written = int(fn(self._tok, self._scr, raw, n, out_buf, len(out_buf)))
        if written < 0:
            raise PairaxError(f"Pairax encode_into failed with error code {written}")
        return written

    @_locked
    def encode_bytes(self, data: bytes | bytearray, *, reset: bool = True) -> List[int]:
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("data must be bytes or bytearray")
        n = len(data)
        if n == 0:
            return []
        if self._owned is not None:
            return _call(self._owned.raw, bytes(data), bool(reset))
        self._ensure_out_buf(n)
        raw = bytes(data) if isinstance(data, bytearray) else data
        fn = self._lib.pairax_encode_reset if reset else self._lib.pairax_encode_warm
        written = int(fn(self._tok, self._scr, raw, n, self._out_buf, self._out_cap))
        if written < 0:
            raise PairaxError(f"Pairax encode failed with error code {written}")
        return self._out_buf[:written]

    @property
    def backend(self):
        """Selected single-string encoder, fixed for the handle lifetime."""
        return self._backend

    def encode(self, text: str, *, reset: bool = True) -> List[int]:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        if self._requires_nfc and not text.isascii():
            text = unicodedata.normalize("NFC", text)
        if self._owned is not None:
            try:
                if reset is True:
                    return self._owned.encode(text)
                return self._owned.encode(text, reset=bool(reset))
            except RuntimeError as exc:
                raise PairaxError(str(exc)) from exc
        if type(text) is str and self._backend != "ctypes":
            addr = self._reset_addr if reset else self._warm_addr
            with self._lock:
                if self._tok is None:
                    raise PairaxError("tokenizer closed")
                try:
                    if self._short and len(text) <= 256:
                        # None means over 256 UTF-8 bytes, before any encoding.
                        ids = self._short(addr, self._tok, self._scr, text)
                        if ids is not None:
                            return ids
                    if self._long:
                        return self._long(addr, self._tok, self._scr, text)
                except RuntimeError as exc:
                    raise PairaxError(str(exc)) from exc
        return self.encode_bytes(text.encode("utf-8"), reset=reset)

    @_locked
    def encode_batch(self, texts: Sequence[str], *, reset: bool = True,
                     workers: int = 1, output: str = "list"):
        """Return lists or (flat uint32 IDs, uintp token offsets) as buffers/NumPy."""
        if type(workers) is not int or not 1 <= workers <= 64:
            raise ValueError("workers must be an integer from 1 to 64")
        if workers != 1 and not reset:
            raise ValueError("reset=False requires workers=1 to preserve memo order")
        return _batch(self, texts, output, workers, reset)

    @_locked
    def pool(self, workers: int = 4) -> "PairaxPool":
        """Create persistent reset-only lanes including the calling thread."""
        if type(workers) is not int or not 1 <= workers <= 64:
            raise ValueError("workers must be an integer from 1 to 64")
        return PairaxPool(self, workers)

    @_locked
    def decode_bytes(self, ids: Sequence[int]) -> bytes:
        n = len(ids)
        if n == 0:
            return b""
        id_arr = (ctypes.c_uint32 * n)(*ids)
        if self._owned is not None:
            return _call(self._owned.decode, list(id_arr))
        cap = max(64, n * 8)
        while True:
            out_buf = ctypes.create_string_buffer(cap)
            written = int(self._lib.pairax_decode(self._tok, id_arr, n, out_buf, cap))
            if written == -2:
                cap *= 2
                continue
            if written < 0:
                raise PairaxError(f"Pairax decode failed with error code {written}")
            return out_buf.raw[:written]

    def decode(self, ids: Sequence[int], errors: str = "replace") -> str:
        return self.decode_bytes(ids).decode("utf-8", errors=errors)

    @_locked
    def fork(self) -> "PairaxTokenizer":
        """Share immutable tables in this process. Each worker gets fresh scratch."""
        obj = type(self).__new__(type(self))
        if self._owned is not None:
            obj._attach(_call(self._owned.fork), self.library_path, "shared", None)
            return obj
        obj.cache_status, obj.cache_error = "shared", None
        obj._init_from_handle(self._lib, self._lib.pairax_clone(self._tok), self._backend)
        return obj

    def close(self) -> None:
        if not hasattr(self, "_lock"):
            return
        with self._lock:
            self._release()

    def _release(self) -> None:
        if self._owned is not None:
            self._tok = None
            _call(self._owned.close)
            return
        if getattr(self, "_scr", None):
            self._lib.pairax_scratch_free(self._scr)
            self._scr = None
        if getattr(self, "_tok", None):
            self._lib.pairax_free(self._tok)
            self._tok = None

    def __enter__(self) -> "PairaxTokenizer":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


Tokenizer = PairaxTokenizer


def _batch(self, texts, output, workers, reset):
    if output not in ("list", "buffer", "numpy"):
        raise ValueError("output must be list, buffer or numpy")
    if output == "numpy":
        import numpy as np
    if isinstance(texts, (str, bytes)):
        raise TypeError("pass a sequence of strings")
    chunks = []
    positions = [0]
    for text in texts:
        if not isinstance(text, str):
            raise TypeError("each document must be str")
        if self._requires_nfc and not text.isascii():
            text = unicodedata.normalize("NFC", text)
        chunk = text.encode("utf-8")
        chunks.append(chunk)
        positions.append(positions[-1] + len(chunk))
    raw = b"".join(chunks)
    del chunks
    n = len(positions) - 1
    if self._owned is not None:
        policy = (False,) if workers is None else (workers, bool(reset))
        flat, ends = _call(self._owned.batch, raw, positions, *policy)
        ids = (ctypes.c_uint32 * (len(flat)//4)).from_buffer_copy(flat)
        offsets = (ctypes.c_size_t * (n+1)).from_buffer_copy(ends)
        return _result(ids, offsets, len(ids), n, output)
    index = ctypes.c_size_t * (n + 1)
    cuts = index(*positions)
    offsets = index()
    ids = (ctypes.c_uint32 * max(1, len(raw)))()
    if self._tok is None:
        raise PairaxError("closed during batch preparation")
    args = (raw, len(raw), cuts, n, ids, len(ids), offsets)
    if workers is None:
        used = self._lib.pairax_pool_batch(self._tok, *args)
    else:
        used = self._lib.pairax_batch(self._tok, self._scr, *args, workers, bool(reset))
    if used < 0:
        raise PairaxError(_read_last_error(self._lib))
    return _result(ids, offsets, used, n, output)


def _result(ids, offsets, used, n, output):
    if output == "numpy":
        import numpy as np
    if output == "list":
        return [ids[offsets[i]:offsets[i+1]] for i in range(n)]
    if output == "numpy":
        return np.frombuffer(ids, dtype=np.uint32, count=used), np.frombuffer(offsets, dtype=np.uintp)
    return (memoryview(ids).cast("B").cast("I")[:used],
            memoryview(offsets).cast("B").cast("N"))



def _native_buffer(obj, scalar, label):
    import sys
    view = memoryview(obj)
    fmt = view.format
    if fmt[:1] in ("@", "=", "<" if sys.byteorder == "little" else ">"):
        fmt = fmt[1:]
    width = ctypes.sizeof(scalar)
    if (view.readonly or view.ndim != 1 or not view.c_contiguous
            or fmt not in ("I", "L", "Q", "N") or view.itemsize != width):
        raise TypeError(f"{label} requires writable contiguous native uint{width * 8}")
    buf = (scalar * len(view)).from_buffer(view)
    if ctypes.addressof(buf) % ctypes.alignment(scalar):
        raise ValueError(f"{label} must be aligned")
    return buf


def _packed(pool, data, positions, output, out_ids=None, out_pos=None):
    import operator
    view = memoryview(data)
    if view.ndim != 1 or view.itemsize != 1 or not view.c_contiguous:
        raise TypeError("expected a contiguous one-dimensional byte buffer")
    size = view.nbytes
    if type(data) is bytes or view.readonly or not size:
        raw = data if type(data) is bytes else bytes(view)
        addr = ctypes.cast(ctypes.c_char_p(raw), ctypes.c_void_p)
    else:
        raw = (ctypes.c_ubyte * size).from_buffer(view)
        addr = ctypes.c_void_p(ctypes.addressof(raw))
    try:
        cuts = _native_buffer(positions, ctypes.c_size_t, "document_offsets")
    except TypeError:
        indexes = [operator.index(x) for x in positions]
        if any(x < 0 or x > size for x in indexes):
            raise ValueError("input byte offset out of range")
        cuts = (ctypes.c_size_t * len(indexes))(*indexes)
    if not len(cuts):
        raise ValueError("expected at least the initial zero offset")
    if output is None:
        ids = _native_buffer(out_ids, ctypes.c_uint32, "output_ids")
        pos = _native_buffer(out_pos, ctypes.c_size_t, "output_offsets")
        if len(ids) < size or len(pos) < len(cuts):
            raise BufferError("reserve one ID per byte and one offset per input boundary")
        spans = [(addr.value, size)] + [(ctypes.addressof(x), ctypes.sizeof(x))
                                       for x in (cuts, ids, pos)]
        for i, (a, alen) in enumerate(spans):
            if any(alen and blen and a < b+blen and b < a+alen for b, blen in spans[:i]):
                raise ValueError("batch buffers must be disjoint")
    else:
        ids = (ctypes.c_uint32 * max(size, 1))()
        pos = (ctypes.c_size_t * len(cuts))()
    if pool._tok is None:
        raise PairaxError("pool closed during input preparation")
    n = len(cuts)-1
    if pool._owned is not None:
        flat, ends = _call(pool._owned.batch, bytes(view), list(cuts), True)
        if len(flat) > ctypes.sizeof(ids) or len(ends) != ctypes.sizeof(cuts):
            raise PairaxError("invalid packed output size")
        ctypes.memmove(ids, flat, len(flat))
        ctypes.memmove(pos, ends, len(ends))
        used = len(flat) // 4
        return used if output is None else _result(ids, pos, used, n, output)
    used = pool._lib.pairax_pool_packed(pool._tok, addr, size, cuts, n, ids, len(ids), pos)
    if used < 0:
        raise PairaxError(_read_last_error(pool._lib))
    return used if output is None else _result(ids, pos, used, n, output)


class PairaxPool:
    """Use Tokenizer.pool(). One pool serializes calls and owns its model."""

    def __init__(self, parent, workers):
        self._lock = threading.RLock()
        self._owned = None
        self._lib = parent._lib
        self._requires_nfc = parent._requires_nfc
        actual = ctypes.c_size_t()
        with parent._lock:
            if parent._owned is not None:
                self._owned, self.workers = _call(parent._owned.pool, workers)
                self._tok = self._owned
                return
            self._tok = self._lib.pairax_pool_new(parent._tok, workers, ctypes.byref(actual))
        if not self._tok:
            raise PairaxError(_read_last_error(self._lib))
        self.workers = actual.value

    @_locked
    def encode_batch(self, texts: Sequence[str], *, output: str = "list"):
        return _batch(self, texts, output, None, True)

    @_locked
    def encode_packed(self, utf8_buffer, document_offsets, *, output="buffer"):
        """Input offsets count UTF-8 bytes. Output offsets count token IDs."""
        if output not in ("buffer", "numpy", "list"):
            raise ValueError("output must be list, buffer or numpy")
        return _packed(self, utf8_buffer, document_offsets, output)

    @_locked
    def encode_into(self, utf8_buffer, document_offsets, output_ids, output_offsets):
        """Write into disjoint uint32 and uintp arrays. Return the used ID count."""
        return _packed(self, utf8_buffer, document_offsets, None, output_ids, output_offsets)

    def close(self):
        with self._lock:
            if getattr(self, "_tok", None):
                if self._owned is not None:
                    _call(self._owned.close)
                else:
                    self._lib.pairax_pool_free(self._tok)
                self._tok = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()

def get_encoding(name: str, *, cache_dir: str | os.PathLike[str] | None = None,
                 offline: bool = False) -> PairaxTokenizer:
    """Open cl100k_base or o200k_base for ordinary text. Close the returned handle.

    First use downloads pinned ranks unless offline=True. Use a private,
    trusted cache directory. Each call returns an independent handle.
    """
    from ._encodings import prepare
    return PairaxTokenizer(prepare(name, cache_dir, offline), cache_path="auto")
