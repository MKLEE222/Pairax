//! Precompiled `.pairax` v1 binary cache with zero-copy `mmap` loading (zero external crates).

use crate::model::{
    Bucket47Cuckoo, Bucket815, NeonModel, PairBucket, PatternKind, PremergeEntry, Ru, Static16Slot,
    Unified,
};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Seek, SeekFrom, Write};
use std::mem::{align_of, size_of};
use std::ops::Deref;
use std::path::Path;
use std::time::UNIX_EPOCH;

pub const CACHE_MAGIC: [u8; 8] = *b"PRISM001";
pub const CACHE_VERSION: u32 = 1;
const SECTION_ALIGN: u64 = 64;

const NUM_SECTIONS: usize = 30;
// Section indices
const SEC_UNIFIED: usize = 0;
const SEC_STATIC47: usize = 1;
const SEC_STATIC815: usize = 2;
const SEC_PAIR_TABLE: usize = 3;
const SEC_PAIR_OVF_FLAGS: usize = 4;
const SEC_STATIC16P: usize = 5;
const SEC_STATIC16P_BYTES: usize = 6;
const SEC_ID_TO_BYTES_META: usize = 7;
const SEC_ID_TO_BYTES_POOL: usize = 8;

const SEC_SEP: usize = 9;
const SEC_DECIMAL: usize = 10;
const SEC_BYTE2ID: usize = 11;
const SEC_EXACT2: usize = 12;
const SEC_PREMERGE2: usize = 13;
const SEC_PREMERGE3_BMP: usize = 14;
const SEC_SPACE_RUN_META: usize = 15;
const SEC_SPACE_RUN_IDS: usize = 16;
const SEC_PAIR_BLOOM: usize = 17;
const SEC_PARTIAL_CROSS_3B: usize = 18;
const SEC_PARTIAL_CROSS_3B_REF: usize = 19;
const SEC_SEAM_DUAL_4K: usize = 20;
const SEC_SEAM_BLOOM_6B: usize = 21;
const SEC_PARTIAL_CROSS_2B: usize = 22;
const SEC_SEAM_BLOOM_4B: usize = 23;
const SEC_STATIC815_OVERFLOW: usize = 24;
const SEC_PAIR_OVERFLOW: usize = 25;

const SEC_RU_FOLLOW: usize = 26;
const SEC_RU_DATA: usize = 27;
const SEC_RU_ATOMS: usize = 28;
const SEC_RU_CHARS: usize = 29;

/// Guaranteed POD byte span `(offset, length)` for `id_to_bytes_meta`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ByteSpan {
    pub off: u32,
    pub len: u32,
}

/// Read-only memory-mapped file region with zero external dependencies.
pub struct MmapRegion {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping_handle: *mut std::ffi::c_void,
}

unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    #[inline(always)]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[cfg(windows)]
    pub fn open_readonly(path: &Path) -> Result<Self, String> {
        use std::os::windows::io::AsRawHandle;
        const PAGE_READONLY: u32 = 0x02;
        const FILE_MAP_READ: u32 = 0x0004;

        #[link(name = "kernel32")]
        extern "system" {
            fn CreateFileMappingW(
                hfile: *mut std::ffi::c_void,
                attrs: *mut std::ffi::c_void,
                protect: u32,
                max_size_high: u32,
                max_size_low: u32,
                name: *const u16,
            ) -> *mut std::ffi::c_void;
            fn MapViewOfFile(
                hfile_mapping: *mut std::ffi::c_void,
                desired_access: u32,
                file_offset_high: u32,
                file_offset_low: u32,
                bytes_to_map: usize,
            ) -> *mut std::ffi::c_void;
            fn UnmapViewOfFile(base_addr: *const std::ffi::c_void) -> i32;
            fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
        }
        let _ = (UnmapViewOfFile, CloseHandle);

        let file = File::open(path)
            .map_err(|e| format!("failed to open cache file '{}': {e}", path.display()))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("failed to stat cache file '{}': {e}", path.display()))?;
        let file_len = meta.len();
        if file_len == 0 {
            return Err(format!("cache file '{}' is empty", path.display()));
        }
        let len: usize = file_len
            .try_into()
            .map_err(|_| "cache file exceeds addressable memory".to_string())?;

        unsafe {
            let hmap = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null_mut(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if hmap.is_null() {
                return Err(format!(
                    "CreateFileMappingW failed for '{}' (os error {})",
                    path.display(),
                    std::io::Error::last_os_error()
                ));
            }
            let view = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, len);
            if view.is_null() {
                let err = std::io::Error::last_os_error();
                CloseHandle(hmap);
                return Err(format!(
                    "MapViewOfFile failed for '{}' (os error {err})",
                    path.display()
                ));
            }
            Ok(Self {
                ptr: view as *const u8,
                len,
                mapping_handle: hmap,
            })
        }
    }

    #[cfg(unix)]
    pub fn open_readonly(path: &Path) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        let map_failed: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;

        extern "C" {
            fn mmap(
                addr: *mut std::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut std::ffi::c_void;
        }

        let file = File::open(path)
            .map_err(|e| format!("failed to open cache file '{}': {e}", path.display()))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("failed to stat cache file '{}': {e}", path.display()))?;
        let file_len = meta.len();
        if file_len == 0 {
            return Err(format!("cache file '{}' is empty", path.display()));
        }
        let len: usize = file_len
            .try_into()
            .map_err(|_| "cache file exceeds addressable memory".to_string())?;

        unsafe {
            let ptr = mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0);
            if ptr == map_failed {
                return Err(format!(
                    "mmap failed for '{}' (os error {})",
                    path.display(),
                    std::io::Error::last_os_error()
                ));
            }
            Ok(Self {
                ptr: ptr as *const u8,
                len,
            })
        }
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            #[link(name = "kernel32")]
            extern "system" {
                fn UnmapViewOfFile(base_addr: *const std::ffi::c_void) -> i32;
                fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
            }
            if !self.ptr.is_null() {
                let _ = UnmapViewOfFile(self.ptr as *const std::ffi::c_void);
            }
            if !self.mapping_handle.is_null() {
                let _ = CloseHandle(self.mapping_handle);
            }
        }
        #[cfg(unix)]
        unsafe {
            extern "C" {
                fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
            }
            if !self.ptr.is_null() && self.len > 0 {
                let _ = munmap(self.ptr as *mut std::ffi::c_void, self.len);
            }
        }
    }
}

/// Read-only buffer backed either by an owned `Vec<T>` or by a zero-copy `MmapRegion`.
///
/// Each view retains its mapping even after extraction from the model.
pub struct TableBuf<T> {
    ptr: *const T,
    len: usize,
    _owned: Option<Vec<T>>,
    _region: Option<std::sync::Arc<MmapRegion>>,
}

unsafe impl<T: Send + Sync> Send for TableBuf<T> {}
unsafe impl<T: Send + Sync> Sync for TableBuf<T> {}

impl<T> TableBuf<T> {
    #[inline]
    pub fn from_vec(v: Vec<T>) -> Self {
        let ptr = v.as_ptr();
        let len = v.len();
        Self {
            ptr,
            len,
            _owned: Some(v),
            _region: None,
        }
    }

    #[inline]
    pub fn empty() -> Self {
        Self::from_vec(Vec::new())
    }

    /// Creates a zero-copy view over an mmap-backed byte slice.
    ///
    /// # Safety
    /// Caller must ensure `bytes` remains alive and immutable for the lifetime of `self`,
    /// and that `T` has no invalid bit patterns for the stored bytes.
    unsafe fn from_mmap_slice(region: &std::sync::Arc<MmapRegion>, bytes: &[u8], count: usize) -> Result<Self, String> {
        let expected = count
            .checked_mul(size_of::<T>())
            .ok_or_else(|| "table byte length overflow".to_string())?;
        if bytes.len() != expected {
            return Err(format!(
                "table byte length mismatch: got {}, expected {}",
                bytes.len(),
                expected
            ));
        }
        if count == 0 {
            return Ok(Self {
                ptr: std::ptr::NonNull::<T>::dangling().as_ptr(),
                len: 0,
                _owned: None,
            _region: Some(region.clone()),
            });
        }
        let addr = bytes.as_ptr() as usize;
        if addr % align_of::<T>() != 0 {
            return Err(format!(
                "mmap section misaligned for {}: addr=0x{addr:x}, align={}",
                std::any::type_name::<T>(),
                align_of::<T>()
            ));
        }
        Ok(Self {
            ptr: bytes.as_ptr() as *const T,
            len: count,
            _owned: None,
            _region: Some(region.clone()),
        })
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        let v = self
            ._owned
            .as_mut()
            .expect("cannot mutably borrow mmap-backed TableBuf");
        v.as_mut_slice()
    }
}

impl<T> Deref for TableBuf<T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

#[derive(Clone, Copy, Default)]
struct SectionDesc {
    offset: u64,
    count: u64,
    byte_len: u64,
}

struct Header {
    magic: [u8; 8],
    version: u32,
    abi_flags: u32,
    file_size: u64,
    source_size: u64,
    source_mtime_sec: u64,
    source_mtime_nsec: u32,
    pattern: u32,
    requires_nfc: u8,
    has_decimal_fast: u8,
    id_is_rank: u8,
    has_dense_2b_seams: u8,
    has_ru: u8,
    _pad: [u8; 3],
    vocab_size: u64,
    static47_mask: u64,
    static47_shift: u32,
    _pad2: u32,
    static815_mask: u64,
    static16p_mask: u64,
    pair_mask: u64,
    pm2_count: u64,
    pm3_count: u64,
    ru_width: u64,
    sections: [SectionDesc; NUM_SECTIONS],
}

const HEADER_BODY_LEN: usize = 8 + 4 + 4 + 8 + 8 + 8 + 4 + 4 + 8 + 8 + 8 + 4 + 4 + 8 + 8 + 8 + 8 + 8 + 8 + NUM_SECTIONS * 24;
const HEADER_TOTAL_LEN: usize = HEADER_BODY_LEN + 8; // + header_checksum (u64)

#[inline]
fn current_abi_flags() -> u32 {
    let mut flags = 0u32;
    if cfg!(target_endian = "little") {
        flags |= 1;
    }
    if cfg!(not(neon_no_cert4)) {
        flags |= 2;
    }
    flags
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn encode_header(hdr: &Header) -> Vec<u8> {
    let mut buf = Vec::with_capacity(HEADER_TOTAL_LEN);
    buf.extend_from_slice(&hdr.magic);
    buf.extend_from_slice(&hdr.version.to_le_bytes());
    buf.extend_from_slice(&hdr.abi_flags.to_le_bytes());
    buf.extend_from_slice(&hdr.file_size.to_le_bytes());
    buf.extend_from_slice(&hdr.source_size.to_le_bytes());
    buf.extend_from_slice(&hdr.source_mtime_sec.to_le_bytes());
    buf.extend_from_slice(&hdr.source_mtime_nsec.to_le_bytes());
    buf.extend_from_slice(&hdr.pattern.to_le_bytes());
    buf.push(hdr.requires_nfc);
    buf.push(hdr.has_decimal_fast);
    buf.push(hdr.id_is_rank);
    buf.push(hdr.has_dense_2b_seams);
    buf.push(hdr.has_ru);
    buf.extend_from_slice(&hdr._pad);
    buf.extend_from_slice(&hdr.vocab_size.to_le_bytes());
    buf.extend_from_slice(&hdr.static47_mask.to_le_bytes());
    buf.extend_from_slice(&hdr.static47_shift.to_le_bytes());
    buf.extend_from_slice(&hdr._pad2.to_le_bytes());
    buf.extend_from_slice(&hdr.static815_mask.to_le_bytes());
    buf.extend_from_slice(&hdr.static16p_mask.to_le_bytes());
    buf.extend_from_slice(&hdr.pair_mask.to_le_bytes());
    buf.extend_from_slice(&hdr.pm2_count.to_le_bytes());
    buf.extend_from_slice(&hdr.pm3_count.to_le_bytes());
    buf.extend_from_slice(&hdr.ru_width.to_le_bytes());
    for s in &hdr.sections {
        buf.extend_from_slice(&s.offset.to_le_bytes());
        buf.extend_from_slice(&s.count.to_le_bytes());
        buf.extend_from_slice(&s.byte_len.to_le_bytes());
    }
    debug_assert_eq!(buf.len(), HEADER_BODY_LEN);
    let csum = fnv1a_64(&buf);
    buf.extend_from_slice(&csum.to_le_bytes());
    debug_assert_eq!(buf.len(), HEADER_TOTAL_LEN);
    buf
}

fn decode_header(raw: &[u8]) -> Result<Header, String> {
    if raw.len() < HEADER_TOTAL_LEN {
        return Err("cache file too short for header".to_string());
    }
    let body = &raw[..HEADER_BODY_LEN];
    let stored_csum = u64::from_le_bytes(raw[HEADER_BODY_LEN..HEADER_TOTAL_LEN].try_into().unwrap());
    let calc_csum = fnv1a_64(body);
    if stored_csum != calc_csum {
        return Err("cache header checksum mismatch".to_string());
    }
    let mut p = 0usize;
    let take_u8 = |p: &mut usize| -> u8 {
        let v = body[*p];
        *p += 1;
        v
    };
    let take_u32 = |p: &mut usize| -> u32 {
        let v = u32::from_le_bytes(body[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    };
    let take_u64 = |p: &mut usize| -> u64 {
        let v = u64::from_le_bytes(body[*p..*p + 8].try_into().unwrap());
        *p += 8;
        v
    };
    let mut magic = [0u8; 8];
    magic.copy_from_slice(&body[p..p + 8]);
    p += 8;
    let version = take_u32(&mut p);
    let abi_flags = take_u32(&mut p);
    let file_size = take_u64(&mut p);
    let source_size = take_u64(&mut p);
    let source_mtime_sec = take_u64(&mut p);
    let source_mtime_nsec = take_u32(&mut p);
    let pattern = take_u32(&mut p);
    let requires_nfc = take_u8(&mut p);
    let has_decimal_fast = take_u8(&mut p);
    let id_is_rank = take_u8(&mut p);
    let has_dense_2b_seams = take_u8(&mut p);
    let has_ru = take_u8(&mut p);
    let _pad = [take_u8(&mut p), take_u8(&mut p), take_u8(&mut p)];
    let vocab_size = take_u64(&mut p);
    let static47_mask = take_u64(&mut p);
    let static47_shift = take_u32(&mut p);
    let _pad2 = take_u32(&mut p);
    let static815_mask = take_u64(&mut p);
    let static16p_mask = take_u64(&mut p);
    let pair_mask = take_u64(&mut p);
    let pm2_count = take_u64(&mut p);
    let pm3_count = take_u64(&mut p);
    let ru_width = take_u64(&mut p);
    let mut sections = [SectionDesc::default(); NUM_SECTIONS];
    for s in &mut sections {
        s.offset = take_u64(&mut p);
        s.count = take_u64(&mut p);
        s.byte_len = take_u64(&mut p);
    }
    debug_assert_eq!(p, HEADER_BODY_LEN);
    Ok(Header {
        magic,
        version,
        abi_flags,
        file_size,
        source_size,
        source_mtime_sec,
        source_mtime_nsec,
        pattern,
        requires_nfc,
        has_decimal_fast,
        id_is_rank,
        has_dense_2b_seams,
        has_ru,
        _pad,
        vocab_size,
        static47_mask,
        static47_shift,
        _pad2,
        static815_mask,
        static16p_mask,
        pair_mask,
        pm2_count,
        pm3_count,
        ru_width,
        sections,
    })
}

fn align_up(v: u64, align: u64) -> u64 {
    let rem = v % align;
    if rem == 0 {
        v
    } else {
        v + (align - rem)
    }
}

fn write_aligned(
    file: &mut File,
    cursor: &mut u64,
    bytes: &[u8],
    count: u64,
) -> Result<SectionDesc, String> {
    let aligned = align_up(*cursor, SECTION_ALIGN);
    if aligned > *cursor {
        let pad = [0u8; SECTION_ALIGN as usize];
        let diff = (aligned - *cursor) as usize;
        file.write_all(&pad[..diff])
            .map_err(|e| format!("failed to write cache padding: {e}"))?;
        *cursor = aligned;
    }
    let offset = *cursor;
    if !bytes.is_empty() {
        file.write_all(bytes)
            .map_err(|e| format!("failed to write cache section: {e}"))?;
    }
    let byte_len = bytes.len() as u64;
    *cursor += byte_len;
    Ok(SectionDesc {
        offset,
        count,
        byte_len,
    })
}

#[inline]
unsafe fn slice_as_bytes<T>(s: &[T]) -> &[u8] {
    std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * size_of::<T>())
}

fn get_section<'a>(raw: &'a [u8], desc: SectionDesc) -> Result<&'a [u8], String> {
    let start: usize = desc
        .offset
        .try_into()
        .map_err(|_| "section offset overflow".to_string())?;
    let len: usize = desc
        .byte_len
        .try_into()
        .map_err(|_| "section length overflow".to_string())?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| "section range overflow".to_string())?;
    if end > raw.len() {
        return Err(format!(
            "section out of bounds: {start}..{end} > {}",
            raw.len()
        ));
    }
    Ok(&raw[start..end])
}

unsafe fn copy_section_vec<T: Copy>(raw: &[u8], desc: SectionDesc) -> Result<Vec<T>, String> {
    let count: usize = desc
        .count
        .try_into()
        .map_err(|_| "section count overflow".to_string())?;
    let expected = count
        .checked_mul(size_of::<T>())
        .ok_or_else(|| "section byte size overflow".to_string())?;
    let bytes = get_section(raw, desc)?;
    if bytes.len() != expected {
        return Err(format!(
            "copied section byte mismatch: got {}, expected {expected}",
            bytes.len()
        ));
    }
    let mut out = Vec::<T>::with_capacity(count);
    if count > 0 {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, expected);
        out.set_len(count);
    }
    Ok(out)
}

unsafe fn copy_section_box_slice<T: Copy>(raw: &[u8], desc: SectionDesc) -> Result<Box<[T]>, String> {
    Ok(copy_section_vec::<T>(raw, desc)?.into_boxed_slice())
}

unsafe fn copy_section_box_array<T: Copy, const N: usize>(
    raw: &[u8],
    desc: SectionDesc,
) -> Result<Box<[T; N]>, String> {
    if desc.count as usize != N {
        return Err(format!(
            "fixed section count mismatch: got {}, expected {N}",
            desc.count
        ));
    }
    let boxed = copy_section_box_slice::<T>(raw, desc)?;
    boxed
        .try_into()
        .map_err(|_| format!("failed to convert section into Box<[T; {N}]>"))
}

unsafe fn copy_section_array<T: Copy + Default, const N: usize>(
    raw: &[u8],
    desc: SectionDesc,
) -> Result<[T; N], String> {
    if desc.count as usize != N {
        return Err(format!(
            "array section count mismatch: got {}, expected {N}",
            desc.count
        ));
    }
    let bytes = get_section(raw, desc)?;
    let expected = N * size_of::<T>();
    if bytes.len() != expected {
        return Err(format!(
            "array section byte mismatch: got {}, expected {expected}",
            bytes.len()
        ));
    }
    let mut out = [T::default(); N];
    if expected > 0 {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, expected);
    }
    Ok(out)
}

pub fn file_source_meta(path: &Path) -> Result<(u64, u64, u32), String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?;
    let size = meta.len();
    let dur = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .unwrap_or_default();
    Ok((size, dur.as_secs(), dur.subsec_nanos()))
}

fn pattern_to_u32(p: PatternKind) -> u32 {
    match p {
        PatternKind::Cl100k => 0,
        PatternKind::O200k => 1,
        PatternKind::Qwen2 => 2,
    }
}

fn u32_to_pattern(v: u32) -> Result<PatternKind, String> {
    match v {
        0 => Ok(PatternKind::Cl100k),
        1 => Ok(PatternKind::O200k),
        2 => Ok(PatternKind::Qwen2),
        other => Err(format!("unknown cached pattern code {other}")),
    }
}

/// Serializes `model` to a 64-byte-aligned `.pairax` v1 binary cache file atomically.
pub fn save_model_cache(
    model: &NeonModel,
    cache_path: &Path,
    source_meta: Option<(u64, u64, u32)>,
) -> Result<(), String> {
    let (src_size, src_sec, src_nsec) = source_meta.unwrap_or((0, 0, 0));
    let mut sections = [SectionDesc::default(); NUM_SECTIONS];

    if let Some(parent) = cache_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create cache dir '{}': {e}", parent.display()))?;
        }
    }

    // One private temporary file per writer, even within a process.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut name = cache_path.file_name().ok_or("missing cache file name")?.to_owned();
    name.push(format!(".tmp.{}.{}", std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let tmp_path = cache_path.with_file_name(name);
    let mut file = File::create_new(&tmp_path)
        .map_err(|e| format!("cannot create {}: {e}", tmp_path.display()))?;
    let result = (|| -> Result<(), String> {
        let placeholder = [0u8; HEADER_TOTAL_LEN];
        file.write_all(&placeholder)
            .map_err(|e| format!("failed to write header placeholder: {e}"))?;
        let mut cursor = HEADER_TOTAL_LEN as u64;

        unsafe {
            // Zero-copy mmap sections
            sections[SEC_UNIFIED] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&model.unified), model.unified.len() as u64)?;
            sections[SEC_STATIC47] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&model.static47), model.static47.len() as u64)?;
            sections[SEC_STATIC815] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&model.static815), model.static815.len() as u64)?;
            sections[SEC_PAIR_TABLE] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&model.pair_table), model.pair_table.len() as u64)?;
            sections[SEC_PAIR_OVF_FLAGS] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&model.pair_ovf_flags), model.pair_ovf_flags.len() as u64)?;
            sections[SEC_STATIC16P] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&model.static16p), model.static16p.len() as u64)?;
            sections[SEC_STATIC16P_BYTES] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&model.static16p_bytes), model.static16p_bytes.len() as u64)?;
            sections[SEC_ID_TO_BYTES_META] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&model.id_to_bytes_meta), model.id_to_bytes_meta.len() as u64)?;
            sections[SEC_ID_TO_BYTES_POOL] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&model.id_to_bytes_pool), model.id_to_bytes_pool.len() as u64)?;

            // Small copied sections
            sections[SEC_SEP] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(model.sep.as_ref()), model.sep.len() as u64)?;
            sections[SEC_DECIMAL] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(model.decimal.as_ref()), model.decimal.len() as u64)?;
            sections[SEC_BYTE2ID] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&model.byte2id), model.byte2id.len() as u64)?;
            sections[SEC_EXACT2] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(model.exact2.as_ref()), model.exact2.len() as u64)?;
            sections[SEC_PREMERGE2] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(model.premerge2.as_ref()), model.premerge2.len() as u64)?;
            sections[SEC_PREMERGE3_BMP] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(model.premerge3_bmp.as_ref()), model.premerge3_bmp.len() as u64)?;

            let mut srm = Vec::<[u16; 2]>::with_capacity(model.space_run_meta.len());
            for &(a, b) in &model.space_run_meta {
                srm.push([a, b]);
            }
            sections[SEC_SPACE_RUN_META] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&srm), srm.len() as u64)?;
            sections[SEC_SPACE_RUN_IDS] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&model.space_run_ids), model.space_run_ids.len() as u64)?;
            sections[SEC_PAIR_BLOOM] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(model.pair_bloom.as_ref()), model.pair_bloom.len() as u64)?;
            sections[SEC_PARTIAL_CROSS_3B] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&model.partial_cross_3b), model.partial_cross_3b.len() as u64)?;
            sections[SEC_PARTIAL_CROSS_3B_REF] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(model.partial_cross_3b_ref.as_ref()), model.partial_cross_3b_ref.len() as u64)?;
            sections[SEC_SEAM_DUAL_4K] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(model.seam_dual_4k.as_ref()), model.seam_dual_4k.len() as u64)?;
            sections[SEC_SEAM_BLOOM_6B] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(model.seam_bloom_6b.as_ref()), model.seam_bloom_6b.len() as u64)?;
            sections[SEC_PARTIAL_CROSS_2B] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(&model.partial_cross_2b), model.partial_cross_2b.len() as u64)?;
            sections[SEC_SEAM_BLOOM_4B] =
                write_aligned(&mut file, &mut cursor, slice_as_bytes(model.seam_bloom_4b.as_ref()), model.seam_bloom_4b.len() as u64)?;

            let mut s815_ovf_bytes = Vec::with_capacity(model.static815_overflow.len() * 20);
            for (&(lo, hi), &id) in &model.static815_overflow {
                s815_ovf_bytes.extend_from_slice(&lo.to_le_bytes());
                s815_ovf_bytes.extend_from_slice(&hi.to_le_bytes());
                s815_ovf_bytes.extend_from_slice(&id.to_le_bytes());
            }
            sections[SEC_STATIC815_OVERFLOW] =
                write_aligned(&mut file, &mut cursor, &s815_ovf_bytes, model.static815_overflow.len() as u64)?;

            let mut pair_ovf_bytes = Vec::with_capacity(model.pair_overflow.len() * 12);
            for (&k, &v) in &model.pair_overflow {
                pair_ovf_bytes.extend_from_slice(&k.to_le_bytes());
                pair_ovf_bytes.extend_from_slice(&v.to_le_bytes());
            }
            sections[SEC_PAIR_OVERFLOW] =
                write_aligned(&mut file, &mut cursor, &pair_ovf_bytes, model.pair_overflow.len() as u64)?;

            let mut ru_width = 0u64;
            if let Some(ref ru) = model.ru {
                ru_width = ru.width as u64;
                sections[SEC_RU_FOLLOW] =
                    write_aligned(&mut file, &mut cursor, slice_as_bytes(&ru.follow), ru.follow.len() as u64)?;
                sections[SEC_RU_DATA] =
                    write_aligned(&mut file, &mut cursor, slice_as_bytes(&ru.data), ru.data.len() as u64)?;
                let mut atoms = Vec::<[u64; 2]>::with_capacity(ru.atoms.len());
                for &(a, b) in &ru.atoms {
                    atoms.push([a as u64, b as u64]);
                }
                sections[SEC_RU_ATOMS] =
                    write_aligned(&mut file, &mut cursor, slice_as_bytes(&atoms), atoms.len() as u64)?;
                sections[SEC_RU_CHARS] =
                    write_aligned(&mut file, &mut cursor, slice_as_bytes(&ru.chars), ru.chars.len() as u64)?;
            }

            let hdr = Header {
                magic: CACHE_MAGIC,
                version: CACHE_VERSION,
                abi_flags: current_abi_flags(),
                file_size: cursor,
                source_size: src_size,
                source_mtime_sec: src_sec,
                source_mtime_nsec: src_nsec,
                pattern: pattern_to_u32(model.pattern),
                requires_nfc: u8::from(model.requires_nfc),
                has_decimal_fast: u8::from(model.has_decimal_fast),
                id_is_rank: u8::from(model.id_is_rank),
                has_dense_2b_seams: u8::from(model.has_dense_2b_seams),
                has_ru: u8::from(model.ru.is_some()),
                _pad: [0; 3],
                vocab_size: model.vocab_size as u64,
                static47_mask: model.static47_mask as u64,
                static47_shift: model.static47_shift,
                _pad2: 0,
                static815_mask: model.static815_mask as u64,
                static16p_mask: model.static16p_mask as u64,
                pair_mask: model.pair_mask as u64,
                pm2_count: model.pm2_count as u64,
                pm3_count: model.pm3_count as u64,
                ru_width,
                sections,
            };
            let hdr_bytes = encode_header(&hdr);
            file.seek(SeekFrom::Start(0))
                .map_err(|e| format!("failed to seek cache header: {e}"))?;
            file.write_all(&hdr_bytes)
                .map_err(|e| format!("failed to write finalized cache header: {e}"))?;
            file.flush()
                .map_err(|e| format!("failed to flush cache file: {e}"))?;
        }
        Ok(())
    })();

    drop(file);
    if let Err(e) = result {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    fs::rename(&tmp_path, cache_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("failed to rename temp cache to '{}': {e}", cache_path.display())
    })?;
    Ok(())
}

/// Loads a `.pairax` v1 binary cache file via zero-copy `mmap`.
pub fn load_model_cache(
    cache_path: &Path,
    expected_source: Option<(u64, u64, u32)>,
) -> Result<NeonModel, String> {
    let mmap = std::sync::Arc::new(MmapRegion::open_readonly(cache_path)?);
    let raw = mmap.as_slice();
    let hdr = decode_header(raw)?;

    if hdr.magic != CACHE_MAGIC {
        return Err("invalid cache magic".to_string());
    }
    if hdr.version != CACHE_VERSION {
        return Err(format!(
            "unsupported cache version {} (expected {})",
            hdr.version, CACHE_VERSION
        ));
    }
    if hdr.abi_flags != current_abi_flags() {
        return Err(format!(
            "cache ABI mismatch: got 0x{:x}, expected 0x{:x}",
            hdr.abi_flags,
            current_abi_flags()
        ));
    }
    if hdr.file_size != raw.len() as u64 {
        return Err(format!(
            "cache file size mismatch: header={}, actual={}",
            hdr.file_size,
            raw.len()
        ));
    }
    if let Some((src_size, src_sec, src_nsec)) = expected_source {
        if hdr.source_size != src_size
            || hdr.source_mtime_sec != src_sec
            || hdr.source_mtime_nsec != src_nsec
        {
            return Err("cache file is stale relative to source tokenizer.json".to_string());
        }
    }

    let pattern = u32_to_pattern(hdr.pattern)?;

    unsafe {
        let unified = TableBuf::<Unified>::from_mmap_slice(
            &mmap,
            get_section(raw, hdr.sections[SEC_UNIFIED])?,
            hdr.sections[SEC_UNIFIED].count as usize,
        )?;
        let static47 = TableBuf::<Bucket47Cuckoo>::from_mmap_slice(
            &mmap,
            get_section(raw, hdr.sections[SEC_STATIC47])?,
            hdr.sections[SEC_STATIC47].count as usize,
        )?;
        let static815 = TableBuf::<Bucket815>::from_mmap_slice(
            &mmap,
            get_section(raw, hdr.sections[SEC_STATIC815])?,
            hdr.sections[SEC_STATIC815].count as usize,
        )?;
        let pair_table = TableBuf::<PairBucket>::from_mmap_slice(
            &mmap,
            get_section(raw, hdr.sections[SEC_PAIR_TABLE])?,
            hdr.sections[SEC_PAIR_TABLE].count as usize,
        )?;
        let pair_ovf_flags = TableBuf::<u8>::from_mmap_slice(
            &mmap,
            get_section(raw, hdr.sections[SEC_PAIR_OVF_FLAGS])?,
            hdr.sections[SEC_PAIR_OVF_FLAGS].count as usize,
        )?;
        let static16p = TableBuf::<Static16Slot>::from_mmap_slice(
            &mmap,
            get_section(raw, hdr.sections[SEC_STATIC16P])?,
            hdr.sections[SEC_STATIC16P].count as usize,
        )?;
        let static16p_bytes = TableBuf::<u8>::from_mmap_slice(
            &mmap,
            get_section(raw, hdr.sections[SEC_STATIC16P_BYTES])?,
            hdr.sections[SEC_STATIC16P_BYTES].count as usize,
        )?;
        let id_to_bytes_meta = TableBuf::<ByteSpan>::from_mmap_slice(
            &mmap,
            get_section(raw, hdr.sections[SEC_ID_TO_BYTES_META])?,
            hdr.sections[SEC_ID_TO_BYTES_META].count as usize,
        )?;
        let id_to_bytes_pool = TableBuf::<u8>::from_mmap_slice(
            &mmap,
            get_section(raw, hdr.sections[SEC_ID_TO_BYTES_POOL])?,
            hdr.sections[SEC_ID_TO_BYTES_POOL].count as usize,
        )?;

        let sep = copy_section_box_array::<u32, 512>(raw, hdr.sections[SEC_SEP])?;
        let decimal = copy_section_box_array::<u16, 1100>(raw, hdr.sections[SEC_DECIMAL])?;
        let byte2id = copy_section_array::<u32, 256>(raw, hdr.sections[SEC_BYTE2ID])?;
        let exact2 = copy_section_box_array::<u32, 65536>(raw, hdr.sections[SEC_EXACT2])?;
        let premerge2 =
            copy_section_box_array::<PremergeEntry, 65536>(raw, hdr.sections[SEC_PREMERGE2])?;
        let premerge3_bmp =
            copy_section_box_array::<u64, 65536>(raw, hdr.sections[SEC_PREMERGE3_BMP])?;

        let srm_vec = copy_section_vec::<[u16; 2]>(raw, hdr.sections[SEC_SPACE_RUN_META])?;
        if srm_vec.len() != 257 {
            return Err("invalid space_run_meta length".to_string());
        }
        let mut space_run_meta = [(0u16, 0u16); 257];
        for (dst, src) in space_run_meta.iter_mut().zip(srm_vec.iter()) {
            *dst = (src[0], src[1]);
        }
        let space_run_ids = copy_section_vec::<u32>(raw, hdr.sections[SEC_SPACE_RUN_IDS])?;
        let pair_bloom = copy_section_box_array::<u64, 32768>(raw, hdr.sections[SEC_PAIR_BLOOM])?;
        let partial_cross_3b =
            copy_section_array::<u64, 16>(raw, hdr.sections[SEC_PARTIAL_CROSS_3B])?;
        let partial_cross_3b_ref =
            copy_section_box_array::<u64, 256>(raw, hdr.sections[SEC_PARTIAL_CROSS_3B_REF])?;
        let seam_dual_4k =
            copy_section_box_array::<[u64; 2], 256>(raw, hdr.sections[SEC_SEAM_DUAL_4K])?;
        let seam_bloom_6b =
            copy_section_box_array::<u64, 8192>(raw, hdr.sections[SEC_SEAM_BLOOM_6B])?;
        let partial_cross_2b =
            copy_section_array::<u64, 32>(raw, hdr.sections[SEC_PARTIAL_CROSS_2B])?;
        let seam_bloom_4b =
            copy_section_box_array::<u64, 512>(raw, hdr.sections[SEC_SEAM_BLOOM_4B])?;

        let s815_ovf_raw = get_section(raw, hdr.sections[SEC_STATIC815_OVERFLOW])?;
        let s815_ovf_n = hdr.sections[SEC_STATIC815_OVERFLOW].count as usize;
        if s815_ovf_raw.len() != s815_ovf_n * 20 {
            return Err("invalid static815_overflow length".to_string());
        }
        let mut static815_overflow = HashMap::with_capacity(s815_ovf_n);
        for k in 0..s815_ovf_n {
            let b = k * 20;
            let lo = u64::from_le_bytes(s815_ovf_raw[b..b + 8].try_into().unwrap());
            let hi = u64::from_le_bytes(s815_ovf_raw[b + 8..b + 16].try_into().unwrap());
            let id = u32::from_le_bytes(s815_ovf_raw[b + 16..b + 20].try_into().unwrap());
            static815_overflow.insert((lo, hi), id);
        }

        let pair_ovf_raw = get_section(raw, hdr.sections[SEC_PAIR_OVERFLOW])?;
        let pair_ovf_n = hdr.sections[SEC_PAIR_OVERFLOW].count as usize;
        if pair_ovf_raw.len() != pair_ovf_n * 12 {
            return Err("invalid pair_overflow length".to_string());
        }
        let mut pair_overflow = HashMap::with_capacity(pair_ovf_n);
        for k in 0..pair_ovf_n {
            let b = k * 12;
            let key = u64::from_le_bytes(pair_ovf_raw[b..b + 8].try_into().unwrap());
            let val = u32::from_le_bytes(pair_ovf_raw[b + 8..b + 12].try_into().unwrap());
            pair_overflow.insert(key, val);
        }

        let ru = if hdr.has_ru != 0 {
            let follow = copy_section_vec::<u64>(raw, hdr.sections[SEC_RU_FOLLOW])?;
            let data = copy_section_vec::<u32>(raw, hdr.sections[SEC_RU_DATA])?;
            let atoms_vec = copy_section_vec::<[u64; 2]>(raw, hdr.sections[SEC_RU_ATOMS])?;
            if atoms_vec.len() != 256 {
                return Err("invalid ru_atoms length".to_string());
            }
            let mut atoms = [(0usize, 0usize); 256];
            for (dst, src) in atoms.iter_mut().zip(atoms_vec.iter()) {
                *dst = (src[0] as usize, src[1] as usize);
            }
            let chars = copy_section_array::<PremergeEntry, 128>(raw, hdr.sections[SEC_RU_CHARS])?;
            Some(Box::new(Ru {
                follow,
                width: hdr.ru_width as usize,
                data,
                atoms,
                chars,
            }))
        } else {
            None
        };

        Ok(NeonModel {
            unified,
            pattern,
            requires_nfc: hdr.requires_nfc != 0,
            has_decimal_fast: hdr.has_decimal_fast != 0,
            vocab_size: hdr.vocab_size as usize,
            id_to_bytes_meta,
            id_to_bytes_pool,
            id_is_rank: hdr.id_is_rank != 0,
            sep,
            decimal,
            byte2id,
            exact2,
            premerge2,
            premerge3_bmp,
            static47,
            static47_mask: hdr.static47_mask as usize,
            static47_shift: hdr.static47_shift,
            static815,
            static815_mask: hdr.static815_mask as usize,
            static815_overflow,
            static16p,
            static16p_mask: hdr.static16p_mask as usize,
            static16p_bytes,
            space_run_meta,
            space_run_ids,
            pair_bloom,
            pair_table,
            pair_ovf_flags,
            pair_mask: hdr.pair_mask as usize,
            pair_overflow,
            partial_cross_3b,
            partial_cross_3b_ref,
            seam_dual_4k,
            seam_bloom_6b,
            has_dense_2b_seams: hdr.has_dense_2b_seams != 0,
            partial_cross_2b,
            seam_bloom_4b,
            ru,
            pm2_count: hdr.pm2_count as usize,
            pm3_count: hdr.pm3_count as usize,
        })
    }
}

/// Loads `cache_path` via zero-copy `mmap` if present and matching `tokenizer_json`'s
/// `(size, mtime)`, otherwise builds from `tokenizer_json` and best-effort saves the cache.
pub fn load_or_build_cached(tokenizer_json: &Path, cache_path: &Path) -> Result<NeonModel, String> {
    open_report(tokenizer_json, cache_path).map(|(m,_)| m)
}

/// Outcome of opening a local, trusted compiled model.
#[derive(Debug)]
pub enum CacheStatus {
    Mapped,
    Built { reason: String },
    MemoryOnly { reason: String, error: String },
}

pub fn open_report(json: &Path, path: &Path) -> Result<(NeonModel, CacheStatus), String> {
    let meta = file_source_meta(json)?;
    if json == path || (path.exists() && json.canonicalize().ok() == path.canonicalize().ok()) {
        return Err("model and cache must be different files".into());
    }
    let reason = match load_model_cache(path, Some(meta)) {
        Ok(m) => return Ok((m, CacheStatus::Mapped)),
        Err(e) => e,
    };
    let m = NeonModel::try_load_tokenizer_json(json)?;
    if file_source_meta(json)? != meta {
        return Err("model changed during compilation".into());
    }
    let status = match save_model_cache(&m, path, Some(meta)) {
        Ok(()) => CacheStatus::Built { reason },
        Err(error) => CacheStatus::MemoryOnly { reason, error },
    };
    Ok((m, status))
}
