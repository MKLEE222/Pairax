# Source notices

The Pairax engine retains the MIT license and original Prism BPE attribution in LICENSE. Generated src/uprop_data.rs adapts the character property tables from toks 0.3.4 into a two-stage Rust representation. The accompanying upstream LICENSE, NOTICE and THIRD_PARTY_NOTICES.md preserve the original notices, including the Unicode license. The upstream notices describe the full upstream project. This package contains no toks executable.

This source distribution omits precomputed Cyrillic acceleration assets and uses the general solver for those spans. No tokenizer JSON, model cache or benchmark corpus is bundled.

The Python named loader uses scanner patterns and rank digests from OpenAI tiktoken 0.12.0 (tiktoken_ext/openai_public.py). See [MIT license](upstream/TIKTOKEN-LICENSE). The rank files are downloaded separately on demand.

The CPython extensions use PyO3 0.25.1. See upstream/PYO3-LICENSE-MIT.
Additional Rust dependency licenses for the Python extensions and their build tools are included in upstream/PYTHON-RUST-NOTICES.txt.
