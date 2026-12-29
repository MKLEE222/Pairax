<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/header-dark.svg">
  <img src="docs/header-light.svg" width="100%" alt="Pairax — Exact byte-pair encoding. Under cl100k_base, integrity produces IDs 396 and 68312.">
</picture>

[Quick start](#quick-start)  ·  [Python](#python)  ·  [Rust](#rust)  ·  [Deployment](docs/deployment.md)  ·  [中文指南](docs/zh.md)

Pairax is a Rust tokenizer with Python bindings for ordinary UTF-8 text under `cl100k_base` and `o200k_base`. It compiles a fixed vocabulary into lookup tables that workers can share through a read-only memory mapping.

## Quick start

Python 3.10+ · Windows x64 or Linux x86-64 (tested baseline glibc 2.35)

    python -m pip install pairax-bpe==1.0.0rc6

    from pairax_bpe import get_encoding

    with get_encoding("cl100k_base") as enc:
        print(enc.encode("integrity"))  # [396, 68312]

Use `o200k_base` for the other vocabulary. First use downloads the selected rank file from OpenAI, checks SHA-256 and builds local tables. Only the vocabulary name goes into the request. Text stays local. No Rust toolchain or tiktoken install is required.

Reuse the handle across requests. Later opens verify the cached JSON and can map the compiled tables. Use `get_encoding("cl100k_base", offline=True)` to forbid downloads. A missing or invalid JSON then raises `PairaxError`. Choose a private, trusted directory with `cache_dir=` or `PAIRAX_CACHE_DIR`. Defaults are %LOCALAPPDATA%/pairax on Windows and $XDG_CACHE_HOME/pairax (usually ~/.cache/pairax) on Linux. Special tokens and chat templates remain application responsibilities.

## One lookup can return two tokens

Take `integrity` as a complete piece under `cl100k_base`. A single-token lookup misses. The answer is still predictable — `int` and `egrity`, in that order.

| Input | Token bytes | Ordered IDs |
| --- | --- | --- |
| `integrity` | `int` · `egrity` | `396` · `68312` |

Pairax precomputes selected two-token answers and places them in spare slots alongside single tokens. It checks the full key before returning IDs. For longer inputs, it can split at boundaries that no legal merge can cross, then reuse the short-piece table. The remaining pieces follow the usual BPE merge order.

[Follow a request](#what-happens-on-a-request) · [Inspect the differential tests](tools/check.py)

Special tokens, chat templates and prompt formatting stay with the caller. The Rust engine uses only the standard library. The CPython wheel selects the Rust CPU library at runtime. The default native PyO3 backend owns the model, scratch space and output vector. Single inputs up to 256 UTF-8 bytes keep the GIL. Larger inputs release it during encoding. Forked handles share the model and get fresh workspaces. A pool owns independent lanes and can outlive its parent.

Inspect `enc.backend` and `enc.library_path`. Set `PAIRAX_BACKEND` before opening a tokenizer. Auto prefers native and falls back on import failure. Explicit library paths select the C ABI. Forced unavailable modes raise PairaxError.

| Mode | Implementation |
| --- | --- |
| auto | Native if available, then adaptive or the available adapter, finally ctypes |
| native | Rust-owned PyO3 tokenizer |
| adaptive | C short bridge and PyO3 C ABI adapter |
| pyo3 | PyO3 C ABI adapter alone |
| bridge | C short bridge with ctypes for longer inputs |
| ctypes | Direct C ABI binding |

The native backend stages packed inputs and copies packed results into caller storage. For throughput-sensitive buffer workloads, compare against adaptive mode on your own batches.

## Source distribution

This build uses the general solver for Cyrillic spans. Generate fresh caches from trusted local vocabularies. The [source notices](docs/NOTICE.md) cover attribution and third-party licenses.

## Try it from source

Use a 64-bit Rust toolchain (tested with Rust 1.91.1 on Windows x64). Run from the repository root.

    cargo build --release --locked
    cargo test --release --locked --tests
    python -m pip install tiktoken==0.12.0
    python tools/export_model.py cl100k_base cl.json
    cargo run --release --bin pairax -- prepare cl.json cl.pairax
    cargo run --release --bin pairax -- mapped cl.pairax "integrity!42 路径规格"

Expected ordinary IDs

    [396, 68312, 0, 2983, 9085, 115, 107, 67669, 75486, 35083]

The optional exporter uses tiktoken's private rank and regex fields. It may download the selected vocabulary on first use. It writes a new Pairax input JSON and refuses to overwrite a file. The runtime needs neither Python nor network access for Rust inference. Supply your own model and generate caches locally in a directory you control.

## Python

For a source build, set PYTHONPATH to the python directory after building the Rust library.

The wheel includes generic and x86-64-v3 libraries. CPU detection selects the library automatically. Set `PAIRAX_CPU=generic` to force the portable x86-64 build. Vocabulary files are separate. To generate `cl.json`, run the export command above from the [source repository](https://github.com/MKLEE222/Pairax).

    from pairax_bpe import Tokenizer

    with Tokenizer("cl.json", cache_path="auto") as root:
        print(root.cache_status, root.cache_error)
        worker = root.fork()
    with worker:
        ids = worker.encode("Hello, world!")
        print(ids, worker.decode(ids))
        print(worker.encode_batch(["東京", "한글", "café"]))

Use one fork per worker thread. Each fork owns its output buffer and scratch. Calls on the same Python handle serialize individual native operations. For an immutable deployment use Tokenizer.from_cache("cl.pairax") after preparing the file. Auto mode uses cl.json.pairax for cl.json.

## Rust

    use pairax_bpe::PairaxTokenizer;

    fn main() -> Result<(), String> {
        let (model, status) = PairaxTokenizer::open_report("cl.json", "cl.pairax")?;
        eprintln!("{status:?}");
        let worker = model.clone();
        let mut scratch = worker.new_scratch();
        let mut ids = Vec::new();
        worker.encode_reset(b"Hello, world!", &mut ids, &mut scratch);
        println!("{ids:?}");
        Ok(())
    }

## What happens on a request

The scanner finds piece boundaries. Short pieces can return one or two IDs after exact key verification. Repeated pieces may reuse earlier results within a workspace. For eligible UTF-8 pieces, the engine can split at certified boundaries. The remaining work follows merge priority and leftmost tie breaking. Cache preparation moves table construction out of the request path. Each new input still goes through tokenization.

## Trust and distribution

Use trusted local models and caches only. The binary format contains native tables used by unsafe code. Keep mappings immutable and replace files atomically. The header checks cannot authenticate the payload. See the deployment guide before sharing caches.

MIT license for the engine. Vocabulary files and benchmark corpora are supplied separately.

## Native batches

    with Tokenizer("cl.json", cache_path="auto") as tok:
        ids, offsets = tok.encode_batch(["hello", "", "世界"], output="buffer")
        print(ids[offsets[2]:offsets[3]].tolist())
        ids, offsets = tok.encode_batch(["hello", "世界"], output="numpy", workers=2)

The default returns lists. Buffer mode exposes memoryviews. NumPy mode requires NumPy and views the same native output layout. Offsets count tokens, including repeated offsets for empty strings. Results own their storage independently of the tokenizer. Python packs UTF-8 input once per batch. Rust writes contiguous worker segments and compacts them in order. A C ABI ID view can retain capacity for one uint32 per input byte. Copy small slices before storing them long term.

Use one worker for small batches and for reset=False. With reset=True, workers=1..64 caps parallelism by available threads and document count. Extra workers are scoped to each call and allocate fresh scratch. Benchmark with your own batch sizes. Rust callers can reuse destination slices via PairaxTokenizer::encode_batch_into. Run python tools/check_batch.py cl.json o.json with NumPy and tiktoken installed for parity and end-to-end timing.

## Persistent worker pool

    with Tokenizer("cl.json", cache_path="auto") as tok:
        with tok.pool(workers=4) as pool:
            for documents in batches:
                ids, offsets = pool.encode_batch(documents, output="buffer")

The caller participates. A four-lane pool starts up to three background threads, capped by available parallelism. Inspect pool.workers for the total lane limit. Each lane retains scratch and temporary storage between calls. Every nonempty document resets its memo epoch. Independent model ownership allows the parent tokenizer to close first. Close pools before process shutdown and create them separately in each process.

Pool calls serialize per handle. A small batch stays on the caller lane. The current 64 KiB scheduling grain is a heuristic. Documents remain intact, so one huge document can limit parallelism. Background lanes copy their assigned input into reusable blocks and return ordered IDs. Memory can remain at a previous high-water mark until close. After an interrupted native dispatch create a fresh pool. Use the sequential tokenizer API for warm memo.

Rust: call tokenizer.pool(4)? and then pool.encode_batch_into(bytes, cuts, ids, offsets)? with mutable output slices. Provide byte cuts including both sentinels, one output ID slot per input byte and one token offset per cut.

Run python tools/check_pool.py cl.json o.json for lifecycle checks and rotating local medians. Pool startup is excluded. Compare against one-shot workers on your own batches.

## Packed UTF-8 and reusable output

    import numpy as np
    from pairax_bpe import Tokenizer

    data = "hello世界".encode()
    cuts = np.array([0, 5, 5, len(data)], dtype=np.uintp)
    ids = np.empty(len(data), dtype=np.uint32)
    ends = np.empty(len(cuts), dtype=np.uintp)
    with Tokenizer("cl.json", cache_path="auto") as tok, tok.pool(4) as pool:
        flat, positions = pool.encode_packed(data, cuts)
        used = pool.encode_into(data, cuts, ids, ends)
        print(ids[:used], ends)

Cuts count UTF-8 bytes from zero through the full buffer. Equal cuts give empty documents. Output offsets count IDs. Packed input must be valid UTF-8 and cuts must respect character boundaries. Use encode_batch for non-ASCII text with NFC models. encode_packed allocates output and accepts buffer (default), numpy or list modes. encode_into requires writable, aligned, contiguous, one-dimensional native uint32 IDs and uintp offsets. Reserve one ID per byte and one offset per cut, including the leading zero. Only the used prefixes are meaningful. Copy before reusing storage if previous results must survive.

Use disjoint buffers. Keep them live and exclusively available through return. In C ABI modes, Python bytes and contiguous writable byte buffers can be borrowed. Read-only views may be copied. Native writable uintp cuts can be borrowed, other integer sequences are converted. Workers still copy input segments and collect intermediate IDs. The Rust equivalent is PairaxPool::encode_packed_into.

Run python tools/check_packed.py cl.json o.json with NumPy and tiktoken installed. Set PAIRAX_TIMING_CSV to append per-round milliseconds. The benchmark compares already prepared inputs, excluding upstream packing, output reservation and pool creation. All paths return flat results.

## Opt-in repeated-document cache (Rust source)

    let mut cache = pairax_bpe::DocumentCache::new(&tokenizer, 4 << 20);
    let mut ids = Vec::new();
    cache.encode(b"some text", &mut ids);
    cache.clear();

Use one cache per trusted client. Entries retain plaintext and IDs for inputs of at least 64 bytes. Candidate samples filter by length and content before full byte equality. The payload budget excludes bookkeeping and the separate encoding workspace. Up to 256 entries use second-chance eviction. Clear invalidates entries without secure erasure. Skip this option on sensitive or mostly unique traffic.

## Deferred document admission

For mixed traffic, use DocumentCache::deferred(&tokenizer, 4 << 20). On a typical repeated document the first call records a hint, the second stores the document and the third can reuse IDs after exact validation. The 256-slot history adds 2 KiB. An evicted hint can delay admission and a collision can cause earlier allocation. Plain warm encoding avoids this overhead for unique inputs.
