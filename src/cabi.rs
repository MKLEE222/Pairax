//! Minimal panic-safe C-ABI bindings for Pairax BPE (`cdylib`).
//!
//! Error codes for `pairax_encode_reset` / `pairax_encode_warm` / `pairax_decode`:
//! - `>= 0`: number of token IDs (or bytes for `pairax_decode`) written to `out_buf`
//! - `-1`: null pointer argument (except empty input) or invalid UTF-8 path
//! - `-2`: insufficient `out_cap`
//! - `-3`: internal panic caught at FFI boundary

use crate::cache::ByteSpan;
use crate::{PatternKind, PairaxScratch, PairaxTokenizer};
use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

thread_local! {
    static STATUS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_last_error(msg: impl Into<String>) {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = msg.into();
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        slot.borrow_mut().clear();
    });
}

/// Copies the calling thread's last error message (UTF-8, not NUL-terminated) into `out_buf`.
/// Returns the total byte length of the error message (may exceed `out_cap` if truncated).
#[no_mangle]
pub extern "C" fn pairax_last_error(out_buf: *mut u8, out_cap: usize) -> usize {
    LAST_ERROR.with(|slot| {
        let msg = slot.borrow();
        let bytes = msg.as_bytes();
        if !out_buf.is_null() && out_cap > 0 && !bytes.is_empty() {
            let n = bytes.len().min(out_cap);
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, n);
            }
        }
        bytes.len()
    })
}

/// Loads a `tokenizer.json` model from a UTF-8 filesystem path.
/// Returns `NULL` on null/invalid arguments or load failure (check `pairax_last_error`).
#[no_mangle]
pub extern "C" fn pairax_load(path_utf8: *const u8, path_len: usize) -> *mut PairaxTokenizer {
    clear_last_error();
    if path_utf8.is_null() || path_len == 0 {
        set_last_error("path pointer is null or empty");
        return std::ptr::null_mut();
    }
    let res = catch_unwind(|| {
        let bytes = unsafe { slice::from_raw_parts(path_utf8, path_len) };
        let path_str = match std::str::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 model path: {e}"));
                return None;
            }
        };
        match PairaxTokenizer::try_load(path_str) {
            Ok(tok) => Some(Box::into_raw(Box::new(tok))),
            Err(err) => {
                set_last_error(err);
                None
            }
        }
    });
    match res {
        Ok(Some(ptr)) => ptr,
        Ok(None) => std::ptr::null_mut(),
        Err(_) => {
            set_last_error("internal panic in pairax_load");
            std::ptr::null_mut()
        }
    }
}

/// Saves precompiled tables from `tok` to a `.pairax` v1 cache file.
/// Returns `0` on success, `-1` on error (check `pairax_last_error`).
#[no_mangle]
pub extern "C" fn pairax_save_cache(
    tok: *const PairaxTokenizer,
    path_utf8: *const u8,
    path_len: usize,
) -> i32 {
    clear_last_error();
    if tok.is_null() || path_utf8.is_null() || path_len == 0 {
        set_last_error("null tokenizer or cache path");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
        let bytes = slice::from_raw_parts(path_utf8, path_len);
        let path_str = match std::str::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 cache path: {e}"));
                return -1;
            }
        };
        match (*tok).save_cache(path_str) {
            Ok(()) => 0,
            Err(err) => {
                set_last_error(err);
                -1
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(_) => {
            set_last_error("internal panic in pairax_save_cache");
            -1
        }
    }
}

/// Loads a precompiled `.pairax` v1 cache file via zero-copy `mmap`.
/// Returns `NULL` on failure (check `pairax_last_error`).
#[no_mangle]
pub extern "C" fn pairax_load_cache(path_utf8: *const u8, path_len: usize) -> *mut PairaxTokenizer {
    clear_last_error();
    if path_utf8.is_null() || path_len == 0 {
        set_last_error("cache path pointer is null or empty");
        return std::ptr::null_mut();
    }
    let res = catch_unwind(|| {
        let bytes = unsafe { slice::from_raw_parts(path_utf8, path_len) };
        let path_str = match std::str::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 cache path: {e}"));
                return None;
            }
        };
        match PairaxTokenizer::try_load_cache(path_str) {
            Ok(tok) => Some(Box::into_raw(Box::new(tok))),
            Err(err) => {
                set_last_error(err);
                None
            }
        }
    });
    match res {
        Ok(Some(ptr)) => ptr,
        Ok(None) => std::ptr::null_mut(),
        Err(_) => {
            set_last_error("internal panic in pairax_load_cache");
            std::ptr::null_mut()
        }
    }
}

/// Loads from `cache_path` via zero-copy `mmap` if fresh relative to `model_path`,
/// otherwise builds from `model_path` and best-effort saves `cache_path`.
#[no_mangle]
pub extern "C" fn pairax_load_cached(
    model_utf8: *const u8,
    model_len: usize,
    cache_utf8: *const u8,
    cache_len: usize,
) -> *mut PairaxTokenizer {
    clear_last_error();
    if model_utf8.is_null() || model_len == 0 || cache_utf8.is_null() || cache_len == 0 {
        set_last_error("model or cache path pointer is null or empty");
        return std::ptr::null_mut();
    }
    let res = catch_unwind(|| {
        let mbytes = unsafe { slice::from_raw_parts(model_utf8, model_len) };
        let cbytes = unsafe { slice::from_raw_parts(cache_utf8, cache_len) };
        let model_str = match std::str::from_utf8(mbytes) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 model path: {e}"));
                return None;
            }
        };
        let cache_str = match std::str::from_utf8(cbytes) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 cache path: {e}"));
                return None;
            }
        };
        match PairaxTokenizer::open_report(model_str, cache_str) {
            Ok((tok, status)) => {
                STATUS.with(|s| s.set(match status {
                    crate::CacheStatus::Built { .. } => 1,
                    crate::CacheStatus::Mapped => 2,
                    crate::CacheStatus::MemoryOnly { error, .. } => { set_last_error(error); 3 }
                }));
                Some(Box::into_raw(Box::new(tok)))
            },
            Err(err) => {
                set_last_error(err);
                None
            }
        }
    });
    match res {
        Ok(Some(ptr)) => ptr,
        Ok(None) => std::ptr::null_mut(),
        Err(_) => {
            set_last_error("internal panic in pairax_load_cached");
            std::ptr::null_mut()
        }
    }
}

/// Frees a `PairaxTokenizer` previously returned by `pairax_load`. Safe on `NULL`.
#[no_mangle]
pub extern "C" fn pairax_free(tok: *mut PairaxTokenizer) {
    if !tok.is_null() {
        let _ = catch_unwind(|| unsafe {
            drop(Box::from_raw(tok));
        });
    }
}

/// Allocates a per-thread `PairaxScratch` workspace (~2.89 MiB).
#[no_mangle]
pub extern "C" fn pairax_scratch_new() -> *mut PairaxScratch {
    catch_unwind(|| Box::into_raw(Box::new(PairaxScratch::new())))
        .unwrap_or(std::ptr::null_mut())
}

/// Frees a `PairaxScratch` previously returned by `pairax_scratch_new`. Safe on `NULL`.
#[no_mangle]
pub extern "C" fn pairax_scratch_free(scr: *mut PairaxScratch) {
    if !scr.is_null() {
        let _ = catch_unwind(|| unsafe {
            drop(Box::from_raw(scr));
        });
    }
}

/// Returns the loaded vocabulary size, or `0` if `tok` is `NULL`.
#[no_mangle]
pub extern "C" fn pairax_vocab_size(tok: *const PairaxTokenizer) -> usize {
    if tok.is_null() {
        return 0;
    }
    unsafe { (*tok).vocab_size() }
}

/// Returns the detected pre-tokenization pattern: `0=Cl100k`, `1=O200k`, `2=Qwen2`, `u32::MAX=null`.
#[no_mangle]
pub extern "C" fn pairax_pattern(tok: *const PairaxTokenizer) -> u32 {
    if tok.is_null() {
        return u32::MAX;
    }
    unsafe {
        match (*tok).pattern() {
            PatternKind::Cl100k => 0,
            PatternKind::O200k => 1,
            PatternKind::Qwen2 => 2,
        }
    }
}

/// Returns `1` if the loaded `tokenizer.json` declares an `NFC` normalizer, else `0`.
#[no_mangle]
pub extern "C" fn pairax_requires_nfc(tok: *const PairaxTokenizer) -> u32 {
    if tok.is_null() {
        return 0;
    }
    unsafe { u32::from((*tok).requires_nfc()) }
}

unsafe fn encode_common(
    tok: *const PairaxTokenizer,
    scr: *mut PairaxScratch,
    text: *const u8,
    text_len: usize,
    out_buf: *mut u32,
    out_cap: usize,
    reset: bool,
) -> isize {
    if tok.is_null() || scr.is_null() || (text_len > 0 && text.is_null()) || (out_cap > 0 && out_buf.is_null()) {
        return -1;
    }
    if text_len == 0 {
        return 0;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let tok_ref = &*tok;
        let scr_ref = &mut *scr;
        let input = slice::from_raw_parts(text, text_len);
        let mut tmp = std::mem::take(&mut scr_ref.cabi_out);
        let n = if reset {
            tok_ref.encode_reset(input, &mut tmp, scr_ref)
        } else {
            tok_ref.encode_warm(input, &mut tmp, scr_ref)
        };
        let ret = if n > out_cap {
            -2
        } else {
            if n > 0 {
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), out_buf, n);
            }
            n as isize
        };
        scr_ref.cabi_out = tmp;
        ret
    }));
    res.unwrap_or(-3)
}

/// Encodes `text` with piece-level memo logically reset (Tier 1 isolated contract).
#[no_mangle]
pub extern "C" fn pairax_encode_reset(
    tok: *const PairaxTokenizer,
    scr: *mut PairaxScratch,
    text: *const u8,
    text_len: usize,
    out_buf: *mut u32,
    out_cap: usize,
) -> isize {
    unsafe { encode_common(tok, scr, text, text_len, out_buf, out_cap, true) }
}

/// Encodes `text` retaining piece-level memo within `scr`.
#[no_mangle]
pub extern "C" fn pairax_encode_warm(
    tok: *const PairaxTokenizer,
    scr: *mut PairaxScratch,
    text: *const u8,
    text_len: usize,
    out_buf: *mut u32,
    out_cap: usize,
) -> isize {
    unsafe { encode_common(tok, scr, text, text_len, out_buf, out_cap, false) }
}

/// Decodes `ids[..ids_len]` into raw bytes written to `out_buf[..out_cap]`.
/// Returns number of bytes written, `-2` if `out_cap` is too small, `-1` on invalid args, `-3` on panic.
#[no_mangle]
pub extern "C" fn pairax_decode(
    tok: *const PairaxTokenizer,
    ids: *const u32,
    ids_len: usize,
    out_buf: *mut u8,
    out_cap: usize,
) -> isize {
    if tok.is_null() || (ids_len > 0 && ids.is_null()) || (out_cap > 0 && out_buf.is_null()) {
        return -1;
    }
    if ids_len == 0 {
        return 0;
    }
    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
        let tok_ref = &*tok;
        let id_slice = slice::from_raw_parts(ids, ids_len);
        let meta = tok_ref.model.id_to_bytes_meta.as_slice();
        let pool = tok_ref.model.id_to_bytes_pool.as_slice();
        let mut written = 0usize;
        for &id in id_slice {
            if let Some(&ByteSpan { off, len }) = meta.get(id as usize) {
                let l = len as usize;
                if l == 0 {
                    continue;
                }
                if written + l > out_cap {
                    return -2;
                }
                let src = pool.as_ptr().add(off as usize);
                std::ptr::copy_nonoverlapping(src, out_buf.add(written), l);
                written += l;
            }
        }
        written as isize
    }));
    res.unwrap_or(-3)
}

#[no_mangle]
pub extern "C" fn pairax_cached_status() -> u8 { STATUS.with(|s| s.get()) }

#[no_mangle]
pub unsafe extern "C" fn pairax_clone(tok: *const PairaxTokenizer) -> *mut PairaxTokenizer {
    if tok.is_null() { return std::ptr::null_mut() }
    Box::into_raw(Box::new((*tok).clone()))
}

/// Query the baseline DLL before loading the x86-64-v3 binary.
#[no_mangle]
pub extern "C" fn pairax_v3_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::is_x86_feature_detected as has;
        has!("avx2") && has!("bmi1") && has!("bmi2") && has!("lzcnt")
            && has!("fma") && has!("f16c") && has!("movbe") && has!("popcnt")
            && has!("sse4.2") && has!("cmpxchg16b") && has!("ssse3") && has!("sse4.1")
            && (unsafe { std::arch::x86_64::__cpuid(0x80000001) }.ecx & 1 != 0)
    }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

/// All buffers must be valid, disjoint and live for this call.
/// cuts and offsets each contain n+1 elements.
#[no_mangle]
pub unsafe extern "C" fn pairax_batch(
    tok: *const PairaxTokenizer, scr: *mut PairaxScratch,
    bytes: *const u8, size: usize, cuts: *const usize, n: usize,
    out: *mut u32, cap: usize, offsets: *mut usize, workers: usize, reset: u8,
) -> isize {
    clear_last_error();
    if tok.is_null() || scr.is_null() || bytes.is_null() || cuts.is_null()
        || out.is_null() || offsets.is_null() || n >= isize::MAX as usize / size_of::<usize>()
        || cap > isize::MAX as usize / 4 || size > cap {
        set_last_error("invalid batch arguments");
        return -1;
    }
    match catch_unwind(AssertUnwindSafe(|| {
        (*tok).encode_batch_into(slice::from_raw_parts(bytes, size),
            slice::from_raw_parts(cuts, n+1), slice::from_raw_parts_mut(out, cap),
            slice::from_raw_parts_mut(offsets, n+1), &mut *scr, workers, reset != 0)
    })) {
        Ok(Ok(count)) => count as isize,
        Ok(Err(e)) => { set_last_error(e); -1 }
        Err(_) => { set_last_error("batch encoding panicked"); -3 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn pairax_pool_new(tok: *const PairaxTokenizer, workers: usize,
                                         actual: *mut usize) -> *mut crate::PairaxPool {
    if tok.is_null() || actual.is_null() { return std::ptr::null_mut(); }
    match catch_unwind(AssertUnwindSafe(|| (*tok).pool(workers))) {
        Ok(Ok(pool)) => { *actual = pool.workers(); return Box::into_raw(Box::new(pool)); }
        Ok(Err(e)) => set_last_error(e),
        Err(_) => set_last_error("pool initialization panicked"),
    }
    std::ptr::null_mut()
}

#[no_mangle]
pub unsafe extern "C" fn pairax_pool_free(pool: *mut crate::PairaxPool) {
    if !pool.is_null() { drop(Box::from_raw(pool)); }
}
#[no_mangle]
pub unsafe extern "C" fn pairax_pool_batch(
    tok: *mut crate::PairaxPool,
    bytes: *const u8, size: usize, cuts: *const usize, n: usize,
    out: *mut u32, cap: usize, offsets: *mut usize,
) -> isize {
    clear_last_error();
    if tok.is_null() || bytes.is_null() || cuts.is_null()
        || out.is_null() || offsets.is_null() || n >= isize::MAX as usize / size_of::<usize>()
        || cap > isize::MAX as usize / 4 || size > cap {
        set_last_error("invalid batch arguments");
        return -1;
    }
    match catch_unwind(AssertUnwindSafe(|| {
        (*tok).encode_batch_into(slice::from_raw_parts(bytes, size),
            slice::from_raw_parts(cuts, n+1), slice::from_raw_parts_mut(out, cap),
            slice::from_raw_parts_mut(offsets, n+1))
    })) {
        Ok(Ok(count)) => count as isize,
        Ok(Err(e)) => { set_last_error(e); -1 }
        Err(_) => { set_last_error("batch encoding panicked"); -3 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn pairax_pool_packed(
    tok: *mut crate::PairaxPool,
    bytes: *const u8, size: usize, cuts: *const usize, n: usize,
    out: *mut u32, cap: usize, offsets: *mut usize,
) -> isize {
    clear_last_error();
    if tok.is_null() || bytes.is_null() || cuts.is_null()
        || out.is_null() || offsets.is_null() || n >= isize::MAX as usize / size_of::<usize>()
        || cap > isize::MAX as usize / 4 || size > cap {
        set_last_error("invalid batch arguments");
        return -1;
    }
    match catch_unwind(AssertUnwindSafe(|| {
        (*tok).encode_packed_into(slice::from_raw_parts(bytes, size),
            slice::from_raw_parts(cuts, n+1), slice::from_raw_parts_mut(out, cap),
            slice::from_raw_parts_mut(offsets, n+1))
    })) {
        Ok(Ok(count)) => count as isize,
        Ok(Err(e)) => { set_last_error(e); -1 }
        Err(_) => { set_last_error("batch encoding panicked"); -3 }
    }
}
