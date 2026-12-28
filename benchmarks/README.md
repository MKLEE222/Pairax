# Pairax RC5 application benchmarks

Use a separate environment with the installed RC5 wheel, NumPy, psutil, tokenizers 0.22.2 and tiktoken 0.12.0. Supply a local CD1 root containing cd1.tsv (tab-delimited file and sha256 columns), cd1/ and models/{cl100k,o200k}_base.tokenizer.json. The precompiled cache is trusted local data. Run with Python assertions enabled.

    python benchmarks/app.py ROOT results/run1
    python benchmarks/short.py ROOT results/run1

For the separate native driver link pairax_bpe, Rust tiktoken 5.9.2 with both vocabulary features, and a static toks 0.3.4 library. Example for a matching Rust target with prebuilt dependencies:

    rustc --edition 2021 -O -L dependency=DEPS --extern pairax_bpe=PAIRAX_RLIB --extern tiktoken=TIKTOKEN_RLIB -L native=TOKS_DIR -l static=toks benchmarks/native.rs -o native

Run once for each V in cl100k and o200k and MODE in warm, reset and nomemo. Redirect stdout to the corresponding CSV.

    ./native ROOT ROOT/models/V_base.tokenizer.json V MODE > results/V-MODE.csv
    python benchmarks/summary.py results

Validate the corpus with app.py first. Keep the same files for all runs. The native driver matches every document against Rust IDs. Reset includes scratch reinitialization for toks and per-document epoch reset for Pairax. Rust remains warm and is excluded from reset summaries. Only toks disables document memo in nomemo. The default repeated-document run keeps every cache enabled. Each native time covers one encode call into a reused vector, summed within each round. No process startup in native timings.

Python list and NumPy panels use ordinary text, one execution lane and complete outputs. OpenAI and HF lists use per-document calls. Pairax uses its batch API with per-document reset. OpenAI flat output includes NumPy concatenation and offset production. Pool comparisons use prepacked input and preallocated output. Timing includes return-value disposal. Startup uses three fresh processes per arm after imports with warm OS and vocabulary caches. RSS deltas include shared mapped pages. Short requests slice 128 bytes every 100 bytes at 50 positions per document and drop incomplete edge characters. Short timing excludes input preparation. Medians use statistics.median and tails use nearest rank. Very short series have unstable tails. Use wall times for comparisons, since Windows process CPU timer resolution is coarse.

Archive only CSV, TSV, JSON metadata and summaries. Exclude local .pairax files, model JSON, binaries and corpus content.

## Repeated documents

Build repeat.rs with the same flags as native.rs and an x86-64-v3 Pairax library. Arguments are ROOT MODEL V MODE [avx2]. Use warm, mixed and miss for MODE. Save stdout as V-repeat6-MODE.csv for default toks and V-repeat7-MODE.csv for explicit AVX2. Run python benchmarks/repeat_summary.py DIRECTORY. Columns after filename are median panel ms for original Pairax, cached Pairax and toks, ratio of toks to cached medians, and cached wins out of 42.

One untimed pass precedes 42 timed rounds. Each arm gets a separate input copy. Document order is deterministically shuffled, arm order rotates. All outputs are checked against Rust tiktoken. Mixed inserts the four-digit round after character 128 in even-numbered documents. Miss changes every document this way. These synthetic edits exercise whole-document misses with warm pieces. Results exclude initialization. The cache uses a 4 MiB payload budget. The toks scratch setting remains default.

## Deferred admission

DocumentCache::deferred(&tokenizer, 4 << 20) keeps the same payload cap as DocumentCache::new and adds a ring of 256 fingerprint slots (2 KiB). Eligible misses record a hint first. A later matching hint permits insertion after encoding. Only exact byte equality can reuse IDs. The ring tracks the last 256 inserted hints, including hints for evicted entries. Collisions can waste capacity. They cannot substitute an answer. clear resets both structures. Use the original warm path for one-off inputs.

Compile admission.rs like repeat.rs. Run ROOT MODEL V MODE [avx2] for warm, miss, scatter and mixed. The optional flag changes both toks tier and shuffle seed. Scatter inserts a changing four-digit number at a varying Unicode offset. Save V-MODE.csv in separate directories per configuration. Run python benchmarks/admission_summary.py DIRECTORY. Rounds 0 and 1 show admission costs. Rounds 2 through 51 rotate five arms with a reversed order every five rounds. The output shows per-panel medians in ms (plain, immediate, deferred, toks, plain replica), paired median percentage differences (immediate/plain, deferred/plain, deferred/replica, replica/plain), final deferred hit count, admissions and payload, then cumulative deferred minus plain times over the first 1, 2 and 3 passes. Startup observations are single samples.
