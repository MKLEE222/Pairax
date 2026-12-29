# Experimental CPython binding

Independent non-publishable crate. Only ordinary UTF-8 encode, reset/warm and close are implemented. Use trusted Pairax JSON from the named loader. Each encoder owns its scratch. A mutex serializes shared calls. The long path drops the lock before reacquiring the GIL. Both paths currently clone the output vector before Python list creation.

Windows x64 reproduction from repository root with Rust, CPython and the RC6 bridge installed, plus tiktoken 0.12.0 for checks. Use v3 only on compatible hardware.

    $env:RUSTFLAGS="-C target-cpu=x86-64-v3"
    $env:CARGO_TARGET_DIR="$pwd/target/pyolab"
    cargo build --release --locked --manifest-path experiments/pyo3/Cargo.toml
    Copy-Item target/pyolab/release/_pairax_rust.dll target/_pairax_rust.pyd
    $env:PYTHONPATH="$pwd/target"
    $env:PAIRAX_BPE_LIB=(Resolve-Path target/pyolab/release/deps/pairax_bpe.dll).Path
    $env:PAIRAX_CACHE_DIR="$pwd/target/models"
    python -c "import pairax_bpe as p; [p.get_encoding(n).close() for n in ('cl100k_base','o200k_base')]"
    python experiments/pyo3/check.py
    python experiments/pyo3/bench.py target/result.csv

The local experiment used Rust 1.91.1 Windows GNU and Zig as linker. The comparison explicitly selects the sibling Rust DLL for the bridge. Code generation can differ from the Rust extension due to linking. Row zero is warmup. These are single-thread synthetic wall-clock diagnostics, including Python list conversion. The 256 and 1024 byte cases repeat a short string. The bridge arm uses ctypes above 256 bytes.
