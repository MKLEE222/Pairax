//! Pairax BPE (`pairax-bpe`): standalone single-core exact BPE tokenizer engine.
//!
//! - Zero external runtime crate dependencies (`std` only).
//! - Strict x86-64 AVX2 primary path (`-C target-cpu=x86-64-v3 -C target-feature=-avx512f,-avx512bw,-avx512vl`);
//!   requires neither AVX-512 nor GFNI.
//! - Portable scalar fallback when compiled without `avx2` (e.g., `-C target-cpu=x86-64`).

pub mod uprop_data;
pub mod cache;
pub mod model;
pub mod scan;
pub mod solve;
pub mod encode;
mod cabi;
pub use cache::CacheStatus;

use std::path::Path;

pub use model::{NeonModel as PairaxModel, PatternKind};
pub use solve::NeonScratch as PairaxScratch;

// Backwards-compatible aliases kept for Stage 2 direct-pairing verification.
pub use model::NeonModel;
pub use solve::NeonScratch;
pub type NeonTokenizer = PairaxTokenizer;

/// Compile-time and runtime CPU feature snapshot for reproducibility logging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuInfo {
    pub avx2_compiled: bool,
    pub bmi2_compiled: bool,
    pub avx512_compiled: bool,
    pub avx2_runtime: bool,
    pub bmi2_runtime: bool,
    pub sse42_runtime: bool,
}

/// Returns `true` when this binary was compiled with AVX2 enabled (and without AVX-512BW).
#[inline]
pub const fn is_avx2_compiled() -> bool {
    cfg!(all(target_arch = "x86_64", target_feature = "avx2"))
}

/// Inspects compile-time target features and runtime x86-64 capabilities.
pub fn cpu_info() -> CpuInfo {
    #[cfg(target_arch = "x86_64")]
    {
        CpuInfo {
            avx2_compiled: cfg!(target_feature = "avx2"),
            bmi2_compiled: cfg!(target_feature = "bmi2"),
            avx512_compiled: cfg!(any(target_feature = "avx512f", target_feature = "avx512bw")),
            avx2_runtime: std::arch::is_x86_feature_detected!("avx2"),
            bmi2_runtime: std::arch::is_x86_feature_detected!("bmi2"),
            sse42_runtime: std::arch::is_x86_feature_detected!("sse4.2"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        CpuInfo {
            avx2_compiled: false,
            bmi2_compiled: false,
            avx512_compiled: false,
            avx2_runtime: false,
            bmi2_runtime: false,
            sse42_runtime: false,
        }
    }
}

/// Standalone exact BPE tokenizer handle.
///
/// The model tables are immutable and `Sync` once loaded; each thread should own
/// its own [`PairaxScratch`] workspace.
#[derive(Clone)]
pub struct PairaxTokenizer {
    pub model: std::sync::Arc<PairaxModel>,
}

impl PairaxTokenizer {
    /// Open a trusted local cache, reporting a hit, rebuild, or persistence failure.
    pub fn open_report(json: impl AsRef<Path>, path: impl AsRef<Path>) -> Result<(Self, CacheStatus),String> {
        let (model, status) = cache::open_report(json.as_ref(), path.as_ref())?;
        Ok((Self { model: model.into() }, status))
    }

    /// Loads a `tokenizer.json` model (`cl100k_base`, `o200k_base`, Llama-3, or `qwen2`/`qwen2.5`).
    pub fn try_load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        Ok(Self {
            model: PairaxModel::try_load_tokenizer_json(path)?.into(),
        })
    }

    /// Loads a `tokenizer.json` model, panicking on error.
    pub fn load<P: AsRef<Path>>(path: P) -> Self {
        Self {
            model: PairaxModel::load_tokenizer_json(path).into(),
        }
    }

    /// Saves precompiled tables to a 64-byte-aligned `.pairax` v1 binary cache file.
    pub fn save_cache<P: AsRef<Path>>(&self, cache_path: P) -> Result<(), String> {
        cache::save_model_cache(&self.model, cache_path.as_ref(), None)
    }

    /// Loads a precompiled `.pairax` v1 cache file via zero-copy `mmap`.
    pub fn try_load_cache<P: AsRef<Path>>(cache_path: P) -> Result<Self, String> {
        Ok(Self {
            model: cache::load_model_cache(cache_path.as_ref(), None)?.into(),
        })
    }

    /// Loads from `cache_path` via zero-copy `mmap` when fresh relative to `model_path`,
    /// otherwise builds from `model_path` and best-effort writes `cache_path`.
    pub fn try_load_cached<P: AsRef<Path>, Q: AsRef<Path>>(
        model_path: P,
        cache_path: Q,
    ) -> Result<Self, String> {
        Ok(Self {
            model: cache::load_or_build_cached(model_path.as_ref(), cache_path.as_ref())?.into(),
        })
    }

    /// Allocates a fresh per-thread encoding scratch workspace.
    pub fn new_scratch(&self) -> PairaxScratch {
        PairaxScratch::new()
    }

    /// Returns the vocabulary size loaded from `tokenizer.json`.
    pub fn vocab_size(&self) -> usize {
        self.model.vocab_size
    }

    /// Returns the detected pre-tokenization pattern (`Cl100k`, `O200k`, or `Qwen2`).
    pub fn pattern(&self) -> PatternKind {
        self.model.pattern
    }

    /// Returns `true` if `tokenizer.json` declares an `NFC` normalizer.
    pub fn requires_nfc(&self) -> bool {
        self.model.requires_nfc
    }

    /// Decodes token IDs into raw bytes, clearing and overwriting `out`.
    pub fn decode_into(&self, ids: &[u32], out: &mut Vec<u8>) {
        self.model.decode_into(ids, out);
    }

    /// Decodes token IDs into a newly allocated byte vector.
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        self.model.decode(ids)
    }

    /// Encodes `text` after logically resetting piece-level memo state (Tier 1 isolated contract).
    /// Clears and overwrites `out`, returning the number of token IDs written.
    #[inline(always)]
    pub fn encode_reset(&self, text: &[u8], out: &mut Vec<u32>, scratch: &mut PairaxScratch) -> usize {
        scratch.reset();
        encode::encode_into(&self.model, text, out, scratch)
    }

    /// Encodes `text` while retaining piece-level memo state across calls within the same workspace.
    /// Clears and overwrites `out`, returning the number of token IDs written.
    #[inline(always)]
    pub fn encode_warm(&self, text: &[u8], out: &mut Vec<u32>, scratch: &mut PairaxScratch) -> usize {
        encode::encode_into(&self.model, text, out, scratch)
    }
}
mod batch;
mod pool;
pub use pool::PairaxPool;
mod document;
pub use document::DocumentCache;
