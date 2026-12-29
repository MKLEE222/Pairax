# Deployment and verification

| Command | Model source | Output |
| --- | --- | --- |
| prepare MODEL CACHE | Reuse or compile a cache | Vocabulary size |
| encode MODEL [TEXT] | Compile JSON | One ID array |
| cached MODEL CACHE [TEXT] | Check source metadata and reuse or rebuild | One ID array |
| mapped CACHE [TEXT] | Read-only cache, source unchecked | One ID array |
| stream MODEL CACHE | One handle per process | One array per UTF-8 line excluding line terminators |
| bench MODEL CACHE [TEXT] | Same policy as cached | First encode and median of 31 reset calls |

Omit TEXT to read stdin to EOF. Diagnostics go to stderr. Cache write failure is fatal for prepare. Other source-backed commands can continue from memory. The library treats the cache path as disposable. Use a unique dedicated .pairax file per trusted model.

The cache stores 30 sections. Nine large tables reference mapped pages. Smaller structures are reconstructed. Each view retains its mapping. Restrict write access to trusted users. A matching v1 header, ABI flags, file length and source size/mtime are freshness hints. An equal-size change preserving mtime can evade detection. Header checks exclude payload bytes. Regenerate after changing build, architecture or model. Never truncate an active mapping. Prepare once, open workers, then retire old versions after the last reader closes. Simultaneous cold loads can duplicate compilation.

Rust clone shares the immutable model. Allocate a separate scratch and Vec per worker. Python fork shares the model, allocates scratch and can outlive the parent. Scratch and output capacity can grow. In a new process open the cache afresh. The OS controls resident pages.

## Rebuild the Windows wheel

Use Windows x64, Python 3.10+ and a 64-bit Rust toolchain. Run in PowerShell with the default Cargo target and no custom flags.

    $env:RUSTFLAGS="-C target-cpu=x86-64"
    cargo build --release --locked --target-dir target/generic
    cargo build --release --locked --manifest-path python/owned/Cargo.toml --target-dir target/owned-generic
    $env:RUSTFLAGS="-C target-cpu=x86-64-v3"
    cargo build --release --locked --target-dir target/fast
    cargo build --release --locked --manifest-path python/owned/Cargo.toml --target-dir target/owned-fast
    Remove-Item Env:RUSTFLAGS
    python -m pip install setuptools
    python tools/build_short.py
    cargo build --release --locked --manifest-path python/native/Cargo.toml --target-dir target/adapter
    python tools/build_wheel.py target/generic/release/pairax_bpe.dll target/fast/release/pairax_bpe.dll target/_short.pyd target/adapter/release/_adaptive.dll target/owned-generic/release/_owned.dll target/owned-fast/release/_owned.dll

The accelerated build requires MSVC Build Tools. For a ctypes-only wheel skip the extension builds and pass only the first two DLLs.

Pass the baseline DLL first. The wheel checks CPU capabilities through that DLL before opening the v3 variant. PAIRAX_CPU=generic forces baseline, v3 requires capable hardware, auto is the default. Inspect library_path on a handle. A custom source library must match the host CPU.

## Reproduce the checks

Install the wheel and tiktoken 0.12.0. Export cl.json as in the README, then run in PowerShell.

    python tools/export_model.py o200k_base o.json
    python tools/check.py cl.json o.json
    $env:PAIRAX_CL100K_JSON=(Resolve-Path cl.json).Path
    $env:PAIRAX_O200K_JSON=(Resolve-Path o.json).Path
    cargo test --release --locked --tests -- --include-ignored --test-threads=1

check.py compares ordinary ordered IDs with tiktoken on six fixed and 1,000 seeded strings per vocabulary. It checks JSON, mapping, decoding and four warm workers surviving parent close. Startup timings use the median of five opens per path in one Python process. Built includes writing a fresh cache. Mapped includes source metadata checks. Shared excludes parent initialization. First request measures a 25-byte mixed string, including Python conversion. OS page cache remains active. Benchmark full documents separately.

## Source inventory

Six files under w2 supply compiled vocabulary-specific lookup data. src/uprop_data.rs supplies generated character properties. Keep these files in source builds. The source archive omits model JSON, binary caches, private workloads, paper drafts and experimental logs. The exporter reads private attributes from the indicated tiktoken version. Review model terms separately when distributing derived assets.
