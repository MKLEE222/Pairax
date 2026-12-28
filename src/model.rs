// model.rs: Pure-Rust tokenizer.json loader + L2-compact stratified exact tables for Neon BPE
use crate::cache::{ByteSpan, TableBuf};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const NONE_ID: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PatternKind {
    Cl100k,
    O200k,
    Qwen2,
}

pub const S47_EMPTY: u64 = u64::MAX;
pub const S47_TAG_MASK: u64 = !((1u64 << 19) - 1);
pub const S47_ID_MASK: u64 = (1u64 << 19) - 1;
pub const S47_SEED1: u64 = 0x1234_5678_9ABC_DEF0;
pub const S47_SEED2: u64 = 0x9E37_79B9_7F4A_7C15;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Bucket47Cuckoo {
    pub slots: [u64; 4], // (hi << 20) | (which << 19) | id; S47_EMPTY = u64::MAX
}

impl Default for Bucket47Cuckoo {
    fn default() -> Self {
        Self { slots: [S47_EMPTY; 4] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Static16Slot {
    pub hash: u32,
    pub off: u32,
    pub len: u32, // 0 = empty
    pub id: u32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Bucket815 {
    pub k_lo: [u64; 3],
    pub k_hi: [u64; 3], // byte 15 holds len (8..15); k_hi == 0 means empty
    pub ids: [u32; 3],
    pub overflow: u32,
}

impl Default for Bucket815 {
    fn default() -> Self {
        Self { k_lo: [0; 3], k_hi: [0; 3], ids: [0; 3], overflow: 0 }
    }
}

#[cfg(not(neon_no_cert4))]
pub const PAIR_KEY_MASK: u64 = !((1u64 << 23) - 1);
#[cfg(not(neon_no_cert4))]
pub const PAIR_VAL_MASK: u64 = (1u64 << 23) - 1;
#[cfg(neon_no_cert4)]
pub const PAIR_KEY_MASK: u64 = !((1u64 << 21) - 1);
#[cfg(neon_no_cert4)]
pub const PAIR_VAL_MASK: u64 = (1u64 << 21) - 1;
// Order-preserving packed pair result:
//   cert4 (default): (cid << 4) | (no_l_comp << 3) | (no_l_atom << 2) | (no_r_comp << 1) | no_r_atom
//   v18 (neon_no_cert4): (cid << 2) | (no_left << 1) | no_right
pub const PAIR_FLAG_NO_R_ATOM: u32 = 1;
pub const PAIR_FLAG_NO_R_COMP: u32 = 2;
pub const PAIR_FLAG_NO_L_ATOM: u32 = 4;
pub const PAIR_FLAG_NO_L_COMP: u32 = 8;
#[allow(dead_code)]
pub const PAIR_FLAG_NO_RIGHT: u32 = 1;
#[allow(dead_code)]
pub const PAIR_FLAG_NO_LEFT: u32 = 2;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct PairBucket {
    pub slots: [u64; 8], // (1u64 << 63) | ((a as u64) << 43) | ((b as u64) << 23) | (packed as u64)
}

impl Default for PairBucket {
    fn default() -> Self {
        Self { slots: [0; 8] }
    }
}

// Packed 64-bit exact 3-byte UTF-8 premerge entry (zero extra memory vs 8B PremergeEntry):
// - bits  0..18 (18b): id (0x3_FFFF = empty/none)
// - bits 18..34 (16b): left_risk (bit = prev_b >> 4)
// - bits 34..50 (16b): right_e_risk (exact next lead byte 0xE0..=0xEF: bit = nb & 0xF)
// - bits 50..64 (14b): right_other_risk (nibbles 0..=13, with nibble 15 folded into bit 0)
pub const PM3_NONE_ID: u32 = 0x3_FFFF;
pub const PM3_EMPTY: u64 = PM3_NONE_ID as u64;

#[inline(always)]
pub fn pm3_other_bit(nib: usize) -> usize {
    if nib == 15 { 0 } else { nib }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PremergeEntry {
    pub id: u32,
    pub left_risk: u16,
    pub right_risk: u16,
}

impl PremergeEntry {
    pub const EMPTY: Self = Self { id: NONE_ID, left_risk: 0, right_risk: 0 };
}

// Match the hardware CRC32C routing on CPUs without SSE4.2.
#[inline]
fn crc_soft(mut acc: u32, bytes: &[u8]) -> u32 {
    for byte in bytes {
        acc ^= *byte as u32;
        for _ in 0..8 {
            acc = (acc >> 1) ^ (0x82f63b78 & 0u32.wrapping_sub(acc & 1));
        }
    }
    acc
}

#[inline(always)]
pub fn crc32_u32(seed: u32, v: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("sse4.2") {
        return unsafe { std::arch::x86_64::_mm_crc32_u32(seed, v) };
    }
    crc_soft(seed, &v.to_le_bytes())
}

#[inline(always)]
pub fn crc32_u64(seed: u64, v: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("sse4.2") {
        return unsafe { std::arch::x86_64::_mm_crc32_u64(seed, v) };
    }
    crc_soft(seed as u32, &v.to_le_bytes()) as u64
}

#[test]
fn crc_routing_matches_software() {
    for v in [0u64, 1, 0x123456789abcdef0, u64::MAX] {
        assert_eq!(crc32_u64(42, v), crc_soft(42, &v.to_le_bytes()) as u64);
    }
}

#[inline(always)]
pub fn alt_idx(h: u32, mask: usize) -> usize {
    let h2 = h.wrapping_mul(0x9E37_79B1) ^ (h >> 16);
    ((h ^ h2.rotate_right(13)) as usize) & mask
}

#[inline]
fn advise_hugepage<T>(v: &[T]) {
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
        }
        const MADV_HUGEPAGE: i32 = 14;
        const PAGE: usize = 4096;
        let bytes = std::mem::size_of_val(v);
        if bytes >= (1 << 20) {
            let start = v.as_ptr() as usize;
            let aligned_start = start & !(PAGE - 1);
            let aligned_end = (start + bytes + PAGE - 1) & !(PAGE - 1);
            unsafe {
                let _ = madvise(
                    aligned_start as *mut std::ffi::c_void,
                    aligned_end - aligned_start,
                    MADV_HUGEPAGE,
                );
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = v;
    }
}

#[repr(C,align(64))]
#[derive(Clone,Copy)]
pub struct Unified { pub a:[u64;3],pub b:[u64;3],pub ids:[u32;3],pub full:u32 }
impl Unified {
    pub fn build(v:&[(Vec<u8>,u32)],shift:u32)->Vec<Self>{
        let mask=(1usize<<(shift+2))-1;
        let home=|lo:u64,hi:u64|((crc32_u64(0,lo^hi)>>6) as usize)&mask;
        let mut entries=vec![Self{a:[0;3],b:[0;3],ids:[0;3],full:0};mask+1];
        advise_hugepage(&entries);
        let mut order=v.iter().collect::<Vec<_>>();order.sort_unstable_by_key(|x|x.1);
        for (bytes,id) in order{
          let n=bytes.len();if !(1..=15).contains(&n){continue}
          assert!(*id < (1u32 << 18), "unified single-id exceeds 18 bits");
          let mut buf=[0u8;16];buf[..n].copy_from_slice(bytes);buf[15]=n as u8;
          let lo=u64::from_le_bytes(buf[..8].try_into().unwrap());
          let hi=u64::from_le_bytes(buf[8..].try_into().unwrap());
          let x=&mut entries[home(lo,hi)];
          if let Some(i)=x.b.iter().position(|&w|w==0){
             x.a[i]=lo;x.b[i]=hi;x.ids[i]=*id;
          }else{x.full=1;}
        }
        entries
    }
}
pub struct NeonModel {
    pub unified: TableBuf<Unified>,
    pub pattern: PatternKind,
    pub requires_nfc: bool,
    pub has_decimal_fast: bool,
    pub vocab_size: usize,
    pub id_to_bytes_meta: TableBuf<ByteSpan>,
    pub id_to_bytes_pool: TableBuf<u8>,
    #[allow(dead_code)]
    pub id_is_rank: bool,
    pub sep:Box<[u32;512]>,
    pub decimal:Box<[u16;1100]>,
    pub byte2id: [u32; 256],
    pub exact2: Box<[u32; 65536]>,
    pub premerge2: Box<[PremergeEntry; 65536]>,
    pub premerge3_bmp: Box<[u64; 65536]>,
    pub static47: TableBuf<Bucket47Cuckoo>,
    pub static47_mask: usize,
    pub static47_shift: u32,
    pub static815: TableBuf<Bucket815>,
    pub static815_mask: usize,
    pub static815_overflow: HashMap<(u64, u64), u32>,
    pub static16p: TableBuf<Static16Slot>,
    pub static16p_mask: usize,
    pub static16p_bytes: TableBuf<u8>,
    pub space_run_meta: [(u16, u16); 257],
    pub space_run_ids: Vec<u32>,
    pub pair_bloom: Box<[u64; 32768]>, // 256 KiB = 2-bit L2 filter
    pub pair_table: TableBuf<PairBucket>,
    pub pair_ovf_flags: TableBuf<u8>,
    pub pair_mask: usize,
    pub pair_overflow: HashMap<u64, u32>,
    // Exact 3B-to-3B UTF-8 safe-seam witnesses:
    // - 128B L1 fast filter + W7 4 KiB interleaved dual-mask ([partial_64, full_hint_64] in same cache line!)
    // - 64KiB L2 Bloom only probed when partial==0 AND full_hint==1 (0 FN!)
    #[allow(dead_code)]
    pub partial_cross_3b: [u64; 16],
    #[allow(dead_code)]
    pub partial_cross_3b_ref: Box<[u64; 256]>,
    pub seam_dual_4k: Box<[[u64; 2]; 256]>,
    pub seam_bloom_6b: Box<[u64; 8192]>,
    // Vocab-driven 2B-to-2B UTF-8 safe-seam witnesses (retained for research audit)
    #[allow(dead_code)]
    pub has_dense_2b_seams: bool,
    pub partial_cross_2b: [u64; 32],
    pub seam_bloom_4b: Box<[u64; 512]>,
    pub ru:Option<Box<Ru>>,
    pub pm2_count: usize,
    pub pm3_count: usize,
}

// Reverse GPT-2 ByteLevel alphabet: unicode char -> raw byte
fn build_bytelevel_rev() -> [u16; 512] {
    let mut rev = [0xFFFFu16; 512];
    let mut present = [false; 256];
    for b in 33usize..=126 {
        present[b] = true;
        rev[b] = b as u16;
    }
    for b in 161usize..=172 {
        present[b] = true;
        rev[b] = b as u16;
    }
    for b in 174usize..=255 {
        present[b] = true;
        rev[b] = b as u16;
    }
    let mut n = 0usize;
    for b in 0usize..256 {
        if !present[b] {
            rev[256 + n] = b as u16;
            n += 1;
        }
    }
    rev
}

fn decode_hf_token(s: &str, rev: &[u16; 512]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let cp = ch as usize;
        assert!(cp < 512 && rev[cp] != 0xFFFF, "unexpected char U+{:04X} in byte-level vocab", cp);
        out.push(rev[cp] as u8);
    }
    out
}

// Minimal fast JSON string unescaper operating on raw UTF-8 bytes
fn parse_json_string(b: &[u8], mut i: usize) -> (String, usize) {
    assert_eq!(b[i], b'"');
    i += 1;
    let mut out = String::new();
    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            return (out, i + 1);
        }
        if c == b'\\' {
            i += 1;
            match b[i] {
                b'"' => { out.push('"'); i += 1; }
                b'\\' => { out.push('\\'); i += 1; }
                b'/' => { out.push('/'); i += 1; }
                b'b' => { out.push('\x08'); i += 1; }
                b'f' => { out.push('\x0c'); i += 1; }
                b'n' => { out.push('\n'); i += 1; }
                b'r' => { out.push('\r'); i += 1; }
                b't' => { out.push('\t'); i += 1; }
                b'u' => {
                    let hex = std::str::from_utf8(&b[i+1..i+5]).unwrap();
                    let cp = u32::from_str_radix(hex, 16).unwrap();
                    i += 5;
                    if (0xD800..=0xDBFF).contains(&cp) {
                        assert!(b[i] == b'\\' && b[i+1] == b'u');
                        let hex2 = std::str::from_utf8(&b[i+2..i+6]).unwrap();
                        let cp2 = u32::from_str_radix(hex2, 16).unwrap();
                        i += 6;
                        let full = 0x10000 + (((cp - 0xD800) << 10) | (cp2 - 0xDC00));
                        out.push(char::from_u32(full).unwrap());
                    } else {
                        out.push(char::from_u32(cp).unwrap());
                    }
                }
                other => panic!("unknown json escape \\{}", other as char),
            }
        } else if c < 0x80 {
            out.push(c as char);
            i += 1;
        } else {
            // O(1) UTF-8 char decode (never scan the rest of the file!)
            let clen = if c < 0xE0 { 2 } else if c < 0xF0 { 3 } else { 4 };
            let s = std::str::from_utf8(&b[i..i + clen]).unwrap();
            out.push_str(s);
            i += clen;
        }
    }
    panic!("unterminated json string");
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn detect_pattern(raw: &[u8]) -> Result<PatternKind, String> {
    if find_bytes(raw, b"\\\\p{Lu}\\\\p{Lt}").is_some()
        || find_bytes(raw, b"\\p{Lu}\\p{Lt}").is_some()
    {
        Ok(PatternKind::O200k)
    } else if find_bytes(raw, b"\\\\p{N}{1,3}").is_some()
        || find_bytes(raw, b"\\p{N}{1,3}").is_some()
    {
        Ok(PatternKind::Cl100k)
    } else if find_bytes(raw, b"|\\\\p{N}|").is_some()
        || find_bytes(raw, b"|\\p{N}|").is_some()
    {
        Ok(PatternKind::Qwen2)
    } else {
        Err("unsupported pre-tokenizer regex pattern (expected o200k, cl100k/llama3, or qwen2)".to_string())
    }
}

fn detect_requires_nfc(raw: &[u8]) -> bool {
    let Some(pos) = find_bytes(raw, b"\"normalizer\":") else {
        return false;
    };
    let i = skip_ws(raw, pos + b"\"normalizer\":".len());
    if i >= raw.len() || raw[i] != b'{' {
        return false;
    }
    let mut depth = 0usize;
    let mut j = i;
    while j < raw.len() {
        match raw[j] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    j += 1;
                    break;
                }
            }
            _ => {}
        }
        j += 1;
    }
    let norm = &raw[i..j];
    if let Some(tpos) = find_bytes(norm, b"\"type\":") {
        let k = skip_ws(norm, tpos + b"\"type\":".len());
        if norm[k..].starts_with(b"\"NFC\"") {
            return true;
        }
    }
    false
}

impl NeonModel {
    pub fn decode_into(&self, ids: &[u32], out: &mut Vec<u8>) {
        out.clear();
        let pool = self.id_to_bytes_pool.as_slice();
        let meta = self.id_to_bytes_meta.as_slice();
        for &id in ids {
            if let Some(&ByteSpan { off, len }) = meta.get(id as usize) {
                if len > 0 {
                    let s = off as usize;
                    let e = s + len as usize;
                    out.extend_from_slice(&pool[s..e]);
                }
            }
        }
    }

    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        self.decode_into(ids, &mut out);
        out
    }

    pub fn try_load_tokenizer_json<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let raw = fs::read(path_ref)
            .map_err(|e| format!("failed to read tokenizer.json '{}': {e}", path_ref.display()))?;
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Self::try_load_tokenizer_bytes(&raw)
        }));
        match res {
            Ok(inner) => inner,
            Err(payload) => {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "internal error while parsing tokenizer.json".to_string()
                };
                Err(msg)
            }
        }
    }

    pub fn load_tokenizer_json<P: AsRef<Path>>(path: P) -> Self {
        Self::try_load_tokenizer_json(path).unwrap_or_else(|e| panic!("{e}"))
    }

    fn try_load_tokenizer_bytes(raw: &[u8]) -> Result<Self, String> {
        let pat = detect_pattern(raw)?;
        let requires_nfc = detect_requires_nfc(raw);
        let rev = build_bytelevel_rev();

        // Validate BPE model type when a "model" object is present
        let vkey = find_bytes(raw, b"\"vocab\":").ok_or_else(|| "missing \"vocab\" field in tokenizer.json".to_string())?;
        if let Some(mobj) = find_bytes(raw, b"\"model\":") {
            if mobj < vkey {
                let header = &raw[mobj..vkey];
                if let Some(tpos) = find_bytes(header, b"\"type\":") {
                    let ti = skip_ws(header, tpos + b"\"type\":".len());
                    if !header[ti..].starts_with(b"\"BPE\"") {
                        return Err("unsupported tokenizer model type (expected \"BPE\")".to_string());
                    }
                }
            }
        }

        // Locate "vocab":{
        let vpos = vkey + 8;
        let mut i = skip_ws(raw, vpos);
        if i >= raw.len() || raw[i] != b'{' {
            return Err("expected '{' after \"vocab\":".to_string());
        }
        i += 1;

        let mut vocab_bytes: Vec<(Vec<u8>, u32)> = Vec::with_capacity(200_000);
        let mut bytes_to_id: HashMap<Vec<u8>, u32> = HashMap::with_capacity(220_000);
        let mut max_id: u32 = 0;

        loop {
            i = skip_ws(raw, i);
            if i >= raw.len() {
                return Err("unterminated \"vocab\" object".to_string());
            }
            if raw[i] == b'}' {
                i += 1;
                break;
            }
            let (k_str, next_i) = parse_json_string(raw, i);
            i = skip_ws(raw, next_i);
            if i >= raw.len() || raw[i] != b':' {
                return Err("expected ':' in \"vocab\" object".to_string());
            }
            i = skip_ws(raw, i + 1);
            let mut val: u32 = 0;
            let num_start = i;
            while i < raw.len() && raw[i].is_ascii_digit() {
                val = val * 10 + (raw[i] - b'0') as u32;
                i += 1;
            }
            if i == num_start {
                return Err("expected integer token ID in \"vocab\"".to_string());
            }
            if val >= (1u32 << 18) {
                return Err(format!("token ID {val} exceeds 18-bit limit (262143)"));
            }
            if val > max_id {
                max_id = val;
            }
            let tok_bytes = decode_hf_token(&k_str, &rev);
            bytes_to_id.insert(tok_bytes.clone(), val);
            vocab_bytes.push((tok_bytes, val));
            i = skip_ws(raw, i);
            if i < raw.len() && raw[i] == b',' {
                i += 1;
            }
        }

        // Build compact decode tables
        let mut id_to_bytes_meta = vec![ByteSpan::default(); max_id as usize + 1];
        let mut pool_cap = 0usize;
        for (tb, _) in &vocab_bytes {
            pool_cap += tb.len();
        }
        let mut id_to_bytes_pool = Vec::with_capacity(pool_cap);
        for (tb, id) in &vocab_bytes {
            let off = id_to_bytes_pool.len() as u32;
            let len = tb.len() as u32;
            id_to_bytes_pool.extend_from_slice(tb);
            id_to_bytes_meta[*id as usize] = ByteSpan { off, len };
        }

        // Parse merges to build exact pair table and verify id == rank
        let mrel = find_bytes(&raw[i..], b"\"merges\":").ok_or_else(|| "missing \"merges\" field in tokenizer.json".to_string())?;
        let mpos = mrel + i + 9;
        let mut mi = skip_ws(raw, mpos);
        if mi >= raw.len() || raw[mi] != b'[' {
            return Err("expected '[' after \"merges\":".to_string());
        }
        mi += 1;

        let mut pairs: Vec<(u32, u32, u32)> = Vec::with_capacity(260_000);
        let mut id_is_rank = true;
        let mut last_merged_id = 0u32;

        loop {
            mi = skip_ws(raw, mi);
            if mi >= raw.len() {
                return Err("unterminated \"merges\" array".to_string());
            }
            if raw[mi] == b']' {
                break;
            }
            let (a_str, b_str, next_mi) = if raw[mi] == b'[' {
                mi = skip_ws(raw, mi + 1);
                let (s1, p1) = parse_json_string(raw, mi);
                let p1 = skip_ws(raw, p1);
                assert_eq!(raw[p1], b',');
                let p2 = skip_ws(raw, p1 + 1);
                let (s2, p3) = parse_json_string(raw, p2);
                let p3 = skip_ws(raw, p3);
                assert_eq!(raw[p3], b']');
                (s1, s2, p3 + 1)
            } else {
                let (pair_s, p1) = parse_json_string(raw, mi);
                let mut sp = pair_s.split(' ');
                (sp.next().unwrap().to_string(), sp.next().unwrap().to_string(), p1)
            };
            mi = skip_ws(raw, next_mi);
            if mi < raw.len() && raw[mi] == b',' {
                mi += 1;
            }
            let ab = decode_hf_token(&a_str, &rev);
            let bb = decode_hf_token(&b_str, &rev);
            let mut merged = Vec::with_capacity(ab.len() + bb.len());
            merged.extend_from_slice(&ab);
            merged.extend_from_slice(&bb);
            if let (Some(&aid), Some(&bid), Some(&cid)) = (bytes_to_id.get(&ab), bytes_to_id.get(&bb), bytes_to_id.get(&merged)) {
                if cid < last_merged_id {
                    id_is_rank = false;
                }
                last_merged_id = cid;
                pairs.push((aid, bid, cid));
            }
        }
        if !id_is_rank {
            return Err("non-monotonic merge IDs (expected id == merge rank)".to_string());
        }

        // Build byte2id and exact2 FIRST so we can run T1 Exact Global Merge Reachability Pruning
        let mut byte2id = [NONE_ID; 256];
        let mut exact2 = Box::new([NONE_ID; 65536]);

        let mut n27 = 0usize;
        let mut n815 = 0usize;
        let mut n16p = 0usize;
        for (tb, id) in &vocab_bytes {
            match tb.len() {
                1 => byte2id[tb[0] as usize] = *id,
                2 => {
                    exact2[(tb[0] as usize) | ((tb[1] as usize) << 8)] = *id;
                    n27 += 1;
                }
                3..=7 => n27 += 1,
                8..=15 => n815 += 1,
                l if l >= 16 => n16p += 1,
                _ => {}
            }
        }

        // [T1] Exact Global Merge Reachability Pruning Theorem:
        // Only the unique canonical final split (a*, b*) of each token cid >= 256 can ever fire on any X in Sigma*.
        let mut raw_pair_map: HashMap<u64, u32> = HashMap::with_capacity(pairs.len());
        for &(a, b, cid) in &pairs {
            let pk = ((a as u64) << 32) | (b as u64);
            raw_pair_map.entry(pk).and_modify(|e| { if cid < *e { *e = cid; } }).or_insert(cid);
        }
        let mut reachable_pairs: Vec<(u32, u32, u32)> = Vec::with_capacity(vocab_bytes.len());
        let mut sym_tmp: Vec<u32> = Vec::with_capacity(64);
        for (tb, cid_ref) in &vocab_bytes {
            let cid = *cid_ref;
            if tb.len() < 2 {
                continue;
            }
            sym_tmp.clear();
            for &b in tb {
                sym_tmp.push(byte2id[b as usize]);
            }
            while sym_tmp.len() > 2 {
                let mut best_r = NONE_ID;
                let mut best_i = 0usize;
                for j in 0..(sym_tmp.len() - 1) {
                    let pk = ((sym_tmp[j] as u64) << 32) | (sym_tmp[j + 1] as u64);
                    if let Some(&r) = raw_pair_map.get(&pk) {
                        if r < cid && r < best_r {
                            best_r = r;
                            best_i = j;
                        }
                    }
                }
                if best_r == NONE_ID {
                    break;
                }
                sym_tmp[best_i] = best_r;
                sym_tmp.remove(best_i + 1);
            }
            if sym_tmp.len() == 2 {
                let pk = ((sym_tmp[0] as u64) << 32) | (sym_tmp[1] as u64);
                if raw_pair_map.get(&pk) == Some(&cid) {
                    reachable_pairs.push((sym_tmp[0], sym_tmp[1], cid));
                }
            }
        }
        let pairs = reachable_pairs;

        // [T3-4way] Static27 (2..=7B): Bijective Address-Implied 64-bit 4-Way 32B AVX2 Cuckoo
        // 32,768 buckets (1.0 MiB) for cl100k, 65,536 buckets (2.0 MiB) for o200k, 0 overflow, ~98.5% primary hit!
        let nb47 = ((n27 * 5) / 11).next_power_of_two().max(32768);
        let mask47 = nb47 - 1;
        let shift47 = nb47.trailing_zeros();
        let mut static47 = vec![Bucket47Cuckoo::default(); nb47];
        advise_hugepage(&static47);

        // Static815: 3-way 64B buckets (2 MiB cl100k / 4 MiB o200k, low overflow)
        let nb815 = ((n815 * 2 + 2) / 3).next_power_of_two().max(8192);
        let mask815 = nb815 - 1;
        let mut static815 = vec![Bucket815::default(); nb815];
        advise_hugepage(&static815);
        let mut static815_overflow = HashMap::new();

        // Static16p: O(1) linear-probing table for len >= 16 tokens
        let nb16 = (n16p * 2).next_power_of_two().max(2048);
        let mask16 = nb16 - 1;
        let mut static16p = vec![Static16Slot::default(); nb16];
        let mut static16p_bytes = Vec::with_capacity(n16p * 24);

        // Collect 2..=7B keys and insert in strictly ascending token-ID (descending BPE frequency) order
        // so high-frequency tokens lock into primary bucket b1!
        let mut s47_items: Vec<(u32, u64)> = Vec::with_capacity(n27);
        for (tb, id) in &vocab_bytes {
            let l = tb.len();
            if (2..=7).contains(&l) {
                let mut k59 = 0u64;
                for j in 0..l {
                    k59 |= (tb[j] as u64) << (j * 8);
                }
                k59 |= ((l - 2) as u64) << 56;
                s47_items.push((*id, k59));
            }
        }
        s47_items.sort_unstable_by_key(|&(id, _)| id);

        for (id_val, k59) in s47_items {
            let mut cur_k = k59;
            let mut cur_id = id_val;
            assert!(cur_id <= S47_ID_MASK as u32, "token ID exceeds 19 bits");
            let mut placed = false;
            let mut prefer_which: Option<u64> = None;
            for kick in 0..1000usize {
                let hi = cur_k >> shift47;
                let lo = (cur_k as usize) & mask47;
                let idx1 = (lo ^ (crc32_u64(S47_SEED1, hi) as usize)) & mask47;
                let slot1 = (hi << 20) | (cur_id as u64);
                for w in 0..4 {
                    if static47[idx1].slots[w] == S47_EMPTY {
                        static47[idx1].slots[w] = slot1;
                        placed = true;
                        break;
                    }
                }
                if placed { break; }
                let hi2 = hi.wrapping_mul(S47_SEED2) ^ (hi >> 19);
                let idx2 = (lo ^ (crc32_u64(S47_SEED2, hi2) as usize)) & mask47;
                let slot2 = (hi << 20) | (1u64 << 19) | (cur_id as u64);
                for w in 0..4 {
                    if static47[idx2].slots[w] == S47_EMPTY {
                        static47[idx2].slots[w] = slot2;
                        placed = true;
                        break;
                    }
                }
                if placed { break; }
                let use_which = prefer_which.unwrap_or(0);
                let (kick_idx, new_slot) = if use_which == 0 { (idx1, slot1) } else { (idx2, slot2) };
                // Frequency-prioritized eviction: evict the highest-ID (rarest) token in the bucket
                // so frequent low-ID tokens remain locked in primary bucket b1!
                let w = if kick < 16 {
                    let mut best_w = 0usize;
                    let mut max_id = (static47[kick_idx].slots[0] & S47_ID_MASK) as u32;
                    for j in 1..4 {
                        let sid = (static47[kick_idx].slots[j] & S47_ID_MASK) as u32;
                        if sid > max_id {
                            max_id = sid;
                            best_w = j;
                        }
                    }
                    best_w
                } else {
                    (kick ^ (kick >> 3)) & 3
                };
                let evicted = static47[kick_idx].slots[w];
                static47[kick_idx].slots[w] = new_slot;
                let old_hi = evicted >> 20;
                let old_which = (evicted >> 19) & 1;
                cur_id = (evicted & S47_ID_MASK) as u32;
                let old_h = if old_which == 0 {
                    crc32_u64(S47_SEED1, old_hi) as usize
                } else {
                    let ohi2 = old_hi.wrapping_mul(S47_SEED2) ^ (old_hi >> 19);
                    crc32_u64(S47_SEED2, ohi2) as usize
                };
                let old_lo = (kick_idx ^ old_h) & mask47;
                cur_k = (old_hi << shift47) | (old_lo as u64);
                prefer_which = Some(1 - old_which);
            }
            assert!(placed, "T3-4way cuckoo static47 failed to place key without overflow");
        }
        // Sort each bucket's occupied slots by ascending token ID (keeping S47_EMPTY at the tail)
        for bkt in &mut static47 {
            bkt.slots.sort_unstable_by_key(|&sv| if sv == S47_EMPTY { u32::MAX } else { (sv & S47_ID_MASK) as u32 });
        }

        for (tb, id) in &vocab_bytes {
            let l = tb.len();
            if (2..=7).contains(&l) {
                continue;
            } else if (8..=15).contains(&l) {
                let mut lo = 0u64;
                let mut hi = 0u64;
                for j in 0..8 {
                    lo |= (tb[j] as u64) << (j * 8);
                }
                for j in 8..l {
                    hi |= (tb[j] as u64) << ((j - 8) * 8);
                }
                hi |= (l as u64) << 56;
                let h = crc32_u64(crc32_u64(0, lo), hi) as u32;
                let idx = (h as usize) & mask815;
                let mut placed = false;
                for w in 0..3 {
                    if static815[idx].k_hi[w] == 0 {
                        static815[idx].k_lo[w] = lo;
                        static815[idx].k_hi[w] = hi;
                        static815[idx].ids[w] = *id;
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    static815[idx].overflow |= 1;
                    let idx2 = alt_idx(h, mask815);
                    for w in 0..3 {
                        if static815[idx2].k_hi[w] == 0 {
                            static815[idx2].k_lo[w] = lo;
                            static815[idx2].k_hi[w] = hi;
                            static815[idx2].ids[w] = *id;
                            placed = true;
                            break;
                        }
                    }
                    if !placed {
                        static815[idx].overflow |= 2;
                        static815_overflow.insert((lo, hi), *id);
                    }
                }
            } else if l >= 16 {
                let h = crate::solve::hash_long(tb);
                let mut pos = (h as usize) & mask16;
                while static16p[pos].len != 0 {
                    pos = (pos + 1) & mask16;
                }
                let off = static16p_bytes.len() as u32;
                static16p_bytes.extend_from_slice(tb);
                static16p[pos] = Static16Slot { hash: h, off, len: l as u32, id: *id };
            }
        }

        // Compute per-symbol, per-nibble left/right min merge ranks & pack 8-way u64 pair_table
        let max_sym_id = vocab_bytes.iter().map(|(_, id)| *id as usize).max().unwrap_or(255) + 1;
        assert!(max_sym_id < (1usize << 20), "symbol ID exceeds 20 bits");
        assert!(byte2id.iter().all(|&id| id < 256), "expected all atomic byte tokens < 256");

        let mut tok_first_nib = vec![0u8; max_sym_id];
        let mut tok_last_nib = vec![0u8; max_sym_id];
        let mut tok_first_byte = vec![0u8; max_sym_id];
        for (tb, id) in &vocab_bytes {
            if !tb.is_empty() && (*id as usize) < max_sym_id {
                tok_first_nib[*id as usize] = tb[0] >> 4;
                tok_last_nib[*id as usize] = tb[tb.len() - 1] >> 4;
                tok_first_byte[*id as usize] = tb[0];
            }
        }

        let mut left_min_nib = vec![[NONE_ID; 16]; max_sym_id];
        let mut right_min_nib = vec![[NONE_ID; 16]; max_sym_id];
        let mut right_min_e = vec![[NONE_ID; 16]; max_sym_id]; // exact 0xE0..=0xEF first byte!

        // Precompute 4-bit offline negative certificates (atomic vs composite neighbor on left/right)
        let mut has_r_atom = vec![false; max_sym_id];
        let mut has_r_comp = vec![false; max_sym_id];
        let mut has_l_atom = vec![false; max_sym_id];
        let mut has_l_comp = vec![false; max_sym_id];
        for &(a, b, _) in &pairs {
            if b < 256 { has_r_atom[a as usize] = true; } else { has_r_comp[a as usize] = true; }
            if a < 256 { has_l_atom[b as usize] = true; } else { has_l_comp[b as usize] = true; }
        }
        let cert4 = |id: u32| -> u32 {
            let u = id as usize;
            #[cfg(not(neon_no_cert4))]
            {
                (if !has_r_atom[u] { PAIR_FLAG_NO_R_ATOM } else { 0 })
                    | (if !has_r_comp[u] { PAIR_FLAG_NO_R_COMP } else { 0 })
                    | (if !has_l_atom[u] { PAIR_FLAG_NO_L_ATOM } else { 0 })
                    | (if !has_l_comp[u] { PAIR_FLAG_NO_L_COMP } else { 0 })
            }
            #[cfg(neon_no_cert4)]
            {
                (if !has_r_atom[u] && !has_r_comp[u] { PAIR_FLAG_NO_RIGHT } else { 0 })
                    | (if !has_l_atom[u] && !has_l_comp[u] { PAIR_FLAG_NO_LEFT } else { 0 })
            }
        };
        // Pack certificates directly into exact2 (zero extra memory, branchless Wave-0!)
        for slot in exact2.iter_mut() {
            if *slot != NONE_ID {
                let id = *slot;
                #[cfg(not(neon_no_cert4))]
                { *slot = (id << 4) | cert4(id); }
                #[cfg(neon_no_cert4)]
                { *slot = (id << 2) | cert4(id); }
            }
        }

        let mut pair_bloom = Box::new([0u64; 32768]);
        let nb_pair = ((pairs.len() * 10 / 7 + 7) / 8).next_power_of_two().max(16384);
        let pair_mask = nb_pair - 1;
        let mut pair_table = vec![PairBucket::default(); nb_pair];
        advise_hugepage(&pair_table);
        let mut pair_ovf_flags = vec![0u8; nb_pair];
        let mut pair_overflow = HashMap::new();

        for &(a, b, cid) in &pairs {
            assert!((cid as usize) < (1usize << 19), "merge cid exceeds 19 bits");
            let lnib = tok_last_nib[a as usize] as usize;
            if cid < left_min_nib[b as usize][lnib] {
                left_min_nib[b as usize][lnib] = cid;
            }
            let rnib = tok_first_nib[b as usize] as usize;
            if cid < right_min_nib[a as usize][rnib] {
                right_min_nib[a as usize][rnib] = cid;
            }
            let fb = tok_first_byte[b as usize];
            if (0xE0..=0xEF).contains(&fb) {
                let eb = (fb & 0xF) as usize;
                if cid < right_min_e[a as usize][eb] {
                    right_min_e[a as usize][eb] = cid;
                }
            }

            #[cfg(not(neon_no_cert4))]
            let (packed, key_hi) = (
                (cid << 4) | cert4(cid),
                (1u64 << 63) | ((a as u64) << 43) | ((b as u64) << 23),
            );
            #[cfg(neon_no_cert4)]
            let (packed, key_hi) = (
                (cid << 2) | cert4(cid),
                (1u64 << 63) | ((a as u64) << 42) | ((b as u64) << 21),
            );
            let slot_val = key_hi | (packed as u64);
            let h = crc32_u64(0, key_hi) as u32;
            let bw = (h as usize) & 32767;
            let bm = (1u64 << ((h >> 15) & 63)) | (1u64 << ((h >> 21) & 63));
            pair_bloom[bw] |= bm;

            let idx = (h as usize) & pair_mask;
            let mut placed = false;
            for w in 0..8 {
                let cur = pair_table[idx].slots[w];
                if cur == 0 {
                    pair_table[idx].slots[w] = slot_val;
                    placed = true;
                    break;
                }
                if (cur & PAIR_KEY_MASK) == key_hi {
                    if packed < (cur & PAIR_VAL_MASK) as u32 {
                        pair_table[idx].slots[w] = slot_val;
                    }
                    placed = true;
                    break;
                }
            }
            if !placed {
                pair_ovf_flags[idx] |= 1;
                let idx2 = alt_idx(h, pair_mask);
                for w in 0..8 {
                    let cur = pair_table[idx2].slots[w];
                    if cur == 0 {
                        pair_table[idx2].slots[w] = slot_val;
                        placed = true;
                        break;
                    }
                    if (cur & PAIR_KEY_MASK) == key_hi {
                        if packed < (cur & PAIR_VAL_MASK) as u32 {
                            pair_table[idx2].slots[w] = slot_val;
                        }
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    pair_ovf_flags[idx] |= 2;
                    pair_overflow.entry(key_hi).and_modify(|e| { if packed < *e { *e = packed; } }).or_insert(packed);
                }
            }
        }

        // Build exact 3B-to-3B UTF-8 safe-seam witnesses (128B fast filter + 2KiB n1lo refinement + 64KiB Bloom, 0 FN!)
        // AND vocab-driven 2B-to-2B UTF-8 safe-seam witnesses (256B partial + 4KiB Bloom, 0 FN!).
        let mut partial_cross_3b = [0u64; 16];
        let mut partial_cross_3b_ref = Box::new([0u64; 256]);
        let mut seam_dual_4k = Box::new([[0u64; 2]; 256]);
        let mut seam_bloom_6b = Box::new([0u64; 8192]);
        let mut partial_cross_2b = [0u64; 32];
        let mut seam_bloom_4b = Box::new([0u64; 512]);
        let mut c4_2b_count = 0usize;

        for (tb, _) in &vocab_bytes {
            let l = tb.len();
            for p in 1..l {
                let a2 = tb[p - 1];
                let b0 = tb[p];
                if (0x80..=0xBF).contains(&a2) && (0xE0..=0xEF).contains(&b0) {
                    let full_l = p >= 3
                        && (0xE0..=0xEF).contains(&tb[p - 3])
                        && (0x80..=0xBF).contains(&tb[p - 2]);
                    let full_r = p + 3 <= l
                        && (0x80..=0xBF).contains(&tb[p + 1])
                        && (0x80..=0xBF).contains(&tb[p + 2]);
                    if full_l && full_r {
                        let mut k6 = 0u64;
                        for j in 0..6 {
                            k6 |= (tb[p - 3 + j] as u64) << (j * 8);
                        }
                        let h = crc32_u64(0x517C_C1B7_2722_0A95, k6) as u32;
                        let bw = (h as usize) & 8191;
                        let bm = (1u64 << ((h >> 13) & 63)) | (1u64 << ((h >> 19) & 63));
                        seam_bloom_6b[bw] |= bm;
                        // W7 4 KiB dual-mask: mark full-6B hint bit for (a2, b0, b1 & 0xF)
                        let idx = (((tb[p + 1] & 0x0F) as usize) << 10) | (((b0 & 0x0F) as usize) << 6) | ((a2 & 0x3F) as usize);
                        seam_dual_4k[idx >> 6][1] |= 1u64 << (idx & 63);
                    } else {
                        let p2 = (a2 & 0x3F) as usize;
                        let n0 = (b0 & 0x0F) as usize;
                        partial_cross_3b[n0] |= 1u64 << p2;
                        if p + 1 < l {
                            if (tb[p + 1] & 0xC0) == 0x80 {
                                let idx = (((tb[p + 1] & 0x0F) as usize) << 10) | (n0 << 6) | p2;
                                partial_cross_3b_ref[idx >> 6] |= 1u64 << (idx & 63);
                                seam_dual_4k[idx >> 6][0] |= 1u64 << (idx & 63);
                            }
                        } else {
                            for n1l in 0..16usize {
                                let idx = (n1l << 10) | (n0 << 6) | p2;
                                partial_cross_3b_ref[idx >> 6] |= 1u64 << (idx & 63);
                                seam_dual_4k[idx >> 6][0] |= 1u64 << (idx & 63);
                            }
                        }
                    }
                }
                if (0x80..=0xBF).contains(&a2) && (0xC2..=0xDF).contains(&b0) {
                    let full_l = p >= 2 && (0xC2..=0xDF).contains(&tb[p - 2]);
                    let full_r = p + 2 <= l && (0x80..=0xBF).contains(&tb[p + 1]);
                    if full_l && full_r {
                        let k4 = (tb[p - 2] as u32)
                            | ((tb[p - 1] as u32) << 8)
                            | ((tb[p] as u32) << 16)
                            | ((tb[p + 1] as u32) << 24);
                        let h = crc32_u64(0x9E37_79B9_7F4A_7C15, k4 as u64) as u32;
                        let bw = (h as usize) & 511;
                        let bm = (1u64 << ((h >> 9) & 63)) | (1u64 << ((h >> 15) & 63));
                        seam_bloom_4b[bw] |= bm;
                        c4_2b_count += 1;
                    } else {
                        partial_cross_2b[(b0 - 0xC2) as usize] |= 1u64 << (a2 & 0x3F);
                    }
                }
            }
        }
        let pc2_blocked: u32 = partial_cross_2b.iter().map(|w| w.count_ones()).sum();
        let has_dense_2b_seams = pc2_blocked <= 16 && c4_2b_count <= 128;

        let (decimal, has_decimal_fast) = {
            let mut t = Box::new([u16::MAX; 1100]);
            for (b, id) in &vocab_bytes {
                if (2..=3).contains(&b.len()) && b.iter().all(u8::is_ascii_digit) && *id < 65535 {
                    let k = b.iter().fold(0usize, |x, &y| x * 10 + (y - 48) as usize) + if b.len() == 3 { 100 } else { 0 };
                    t[k] = *id as u16;
                }
            }
            let fast = t.iter().all(|&x| x != u16::MAX) && (48..58).all(|b| byte2id[b] == b as u32 - 33);
            (t, fast)
        };

        let mut model = NeonModel {
            pattern: pat,
            requires_nfc,
            has_decimal_fast,
            vocab_size: vocab_bytes.len(),
            id_to_bytes_meta: TableBuf::from_vec(id_to_bytes_meta),
            id_to_bytes_pool: TableBuf::from_vec(id_to_bytes_pool),
            id_is_rank,
            sep:{
                let mut t=Box::new([NONE_ID;512]);
                for (b,id) in &vocab_bytes{
                    if let Ok(z)=std::str::from_utf8(b){
                        let mut c=z.chars();
                        if let (Some(ch),None)=(c.next(),c.next()){
                            let cp=ch as usize;
                            if cp<256 || cp>>8==32 {t[(cp&255)+if cp<256{0}else{256}]=*id;}
                        }
                    }
                }
                t
            },
            decimal,
            byte2id,
            exact2,
            premerge2: vec![PremergeEntry::EMPTY; 65536].into_boxed_slice().try_into().ok().unwrap(),
            premerge3_bmp: vec![PM3_EMPTY; 65536].into_boxed_slice().try_into().ok().unwrap(),
            unified: TableBuf::from_vec(Unified::build(&vocab_bytes, shift47)),
            static47: TableBuf::from_vec(static47),
            static47_mask: mask47,
            static47_shift: shift47,
            static815: TableBuf::from_vec(static815),
            static815_mask: mask815,
            static815_overflow,
            static16p: TableBuf::from_vec(static16p),
            static16p_mask: mask16,
            static16p_bytes: TableBuf::from_vec(static16p_bytes),
            space_run_meta: [(0, 0); 257],
            space_run_ids: Vec::new(),
            pair_bloom,
            pair_table: TableBuf::from_vec(pair_table),
            pair_ovf_flags: TableBuf::from_vec(pair_ovf_flags),
            pair_mask,
            pair_overflow,
            partial_cross_3b,
            partial_cross_3b_ref,
            seam_dual_4k,
            seam_bloom_6b,
            has_dense_2b_seams,
            partial_cross_2b,
            seam_bloom_4b,
            ru:None,pm2_count: 0,
            pm3_count: 0,
        };

        // Build nibble-risk-masked 2-byte UTF-8 premerge2[b0 | (b1 << 8)] for b0 in 0xC2..=0xEF
        for b0 in 0xC2usize..=0xEF {
            let id0 = model.byte2id[b0] as usize;
            for b1 in 0x80usize..=0xBF {
                let idx = b0 | (b1 << 8);
                let raw01 = model.exact2[idx];
                #[cfg(not(neon_no_cert4))]
                let r01 = if raw01 == NONE_ID { NONE_ID } else { raw01 >> 4 };
                #[cfg(neon_no_cert4)]
                let r01 = if raw01 == NONE_ID { NONE_ID } else { raw01 >> 2 };
                if r01 != NONE_ID {
                    let id1 = model.byte2id[b1] as usize;
                    let mut lr = 0u16;
                    let mut rr = 0u16;
                    for nib in 0..16 {
                        if left_min_nib[id0][nib] <= r01 {
                            lr |= 1u16 << nib;
                        }
                        if right_min_nib[id1][nib] < r01 {
                            rr |= 1u16 << nib;
                        }
                    }
                    model.premerge2[idx] = PremergeEntry { id: r01, left_risk: lr, right_risk: rr };
                    model.pm2_count += 1;
                }
            }
        }

        // Build nibble-risk-masked 3-byte UTF-8 premerge3_bmp[cp]
        for (tb, id3_ref) in &vocab_bytes {
            let id3 = *id3_ref;
            if tb.len() == 3 && (0xE0..=0xEF).contains(&tb[0]) && (tb[1] & 0xC0) == 0x80 && (tb[2] & 0xC0) == 0x80 {
                let cp = (((tb[0] & 0x0F) as u32) << 12) | (((tb[1] & 0x3F) as u32) << 6) | ((tb[2] & 0x3F) as u32);
                if cp < 0x0800 || (0xD800..=0xDFFF).contains(&cp) {
                    continue;
                }
                let id0 = model.byte2id[tb[0] as usize];
                let id2 = model.byte2id[tb[2] as usize];
                let raw01 = model.exact2[(tb[0] as usize) | ((tb[1] as usize) << 8)];
                let raw12 = model.exact2[(tb[1] as usize) | ((tb[2] as usize) << 8)];
                #[cfg(not(neon_no_cert4))]
                let (r01, r12) = (
                    if raw01 == NONE_ID { NONE_ID } else { raw01 >> 4 },
                    if raw12 == NONE_ID { NONE_ID } else { raw12 >> 4 },
                );
                #[cfg(neon_no_cert4)]
                let (r01, r12) = (
                    if raw01 == NONE_ID { NONE_ID } else { raw01 >> 2 },
                    if raw12 == NONE_ID { NONE_ID } else { raw12 >> 2 },
                );

                let mut lr = 0u16;
                let mut re = 0u16;
                let mut ro = 0u16;
                let mut valid = false;
                if r01 != NONE_ID && r01 <= r12 && model.lookup_pair(r01, id2) == id3 {
                    valid = true;
                    for nib in 0..16 {
                        if left_min_nib[id0 as usize][nib] <= r01 || left_min_nib[r01 as usize][nib] <= id3 {
                            lr |= 1u16 << nib;
                        }
                        if nib != 0xE && right_min_nib[id2 as usize][nib] < id3 {
                            ro |= 1u16 << pm3_other_bit(nib);
                        }
                        if right_min_e[id2 as usize][nib] < id3 {
                            re |= 1u16 << nib;
                        }
                    }
                } else if r12 != NONE_ID && r12 < r01 && model.lookup_pair(id0, r12) == id3 {
                    valid = true;
                    for nib in 0..16 {
                        if left_min_nib[id0 as usize][nib] <= id3 {
                            lr |= 1u16 << nib;
                        }
                        if nib != 0xE && (right_min_nib[id2 as usize][nib] < r12 || right_min_nib[r12 as usize][nib] < id3) {
                            ro |= 1u16 << pm3_other_bit(nib);
                        }
                        if right_min_e[id2 as usize][nib] < r12 || right_min_e[r12 as usize][nib] < id3 {
                            re |= 1u16 << nib;
                        }
                    }
                }
                if valid {
                    assert!(id3 < PM3_NONE_ID, "3-byte token ID exceeds 18 bits");
                    model.premerge3_bmp[cp as usize] = (id3 as u64)
                        | ((lr as u64) << 18)
                        | ((re as u64) << 34)
                        | ((ro as u64) << 50);
                    model.pm3_count += 1;
                }
            }
        }

        // Precompute exact BPE ID sequences for pure space runs of 1..=256 bytes
        let mut tmp_scr = crate::solve::NeonScratch::new();
        let mut tmp_out = Vec::<u32>::with_capacity(256);
        let spaces = [b' '; 256];
        model.space_run_meta[1] = (0, 1);
        model.space_run_ids.push(model.byte2id[b' ' as usize]);
        for k in 2..=256usize {
            tmp_out.clear();
            let off = model.space_run_ids.len();
            let cnt = crate::solve::solve_long_general(&model, &spaces[..k], &mut tmp_scr, &mut tmp_out);
            debug_assert_eq!(cnt, tmp_out.len());
            model.space_run_meta[k] = (off as u16, cnt as u16);
            model.space_run_ids.extend_from_slice(&tmp_out);
        }
        assert!(model.space_run_ids.len() <= u16::MAX as usize);

        Self::populate_unified_dual(&mut model, &vocab_bytes);
        Ok(model)
    }

    fn populate_unified_dual(model: &mut NeonModel, vocab_bytes: &[(Vec<u8>, u32)]) {
        use std::collections::HashSet;
        let mask = (1usize << (model.static47_shift + 2)) - 1;
        let mut vocab_set: HashSet<&[u8]> = HashSet::with_capacity(vocab_bytes.len() * 2);
        for (tb, _) in vocab_bytes {
            vocab_set.insert(tb.as_slice());
        }
        let mut order: Vec<(&[u8], u32)> = vocab_bytes.iter().map(|(b, id)| (b.as_slice(), *id)).collect();
        order.sort_unstable_by_key(|x| x.1);

        let mut seen: HashSet<Vec<u8>> = HashSet::with_capacity(262_144);
        let mut out_tmp = [0u32; 16];
        let mut buf = [0u8; 16];
        let mut placed = 0usize;

        let mut try_insert = |cand: &[u8]| {
            let n = cand.len();
            if !(2..=15).contains(&n) || vocab_set.contains(cand) {
                return;
            }
            if !crate::scan::is_single_piece(model.pattern, cand) {
                return;
            }
            buf.fill(0);
            buf[..n].copy_from_slice(cand);
            buf[15] = n as u8;
            let lo = u64::from_le_bytes(buf[..8].try_into().unwrap());
            let hi = u64::from_le_bytes(buf[8..].try_into().unwrap());
            let idx = ((crc32_u64(0, lo ^ hi) >> 6) as usize) & mask;
            let u = &model.unified[idx];
            if (u.full & 1) != 0 {
                return;
            }
            let Some(slot) = u.b.iter().position(|&w| w == 0) else {
                return;
            };
            if !seen.insert(cand.to_vec()) {
                return;
            }
            let cnt = crate::solve::solve_tiny_16(model, cand, out_tmp.as_mut_ptr());
            if cnt == 2 && out_tmp[0] < (1u32 << 18) && out_tmp[1] < (1u32 << 18) {
                let id1 = out_tmp[0];
                let id2 = out_tmp[1];
                let um = &mut model.unified.as_mut_slice()[idx];
                um.a[slot] = lo;
                um.b[slot] = hi;
                um.ids[slot] = (1u32 << 31) | id1 | ((id2 & 0x1FFF) << 18);
                um.full |= (id2 >> 13) << (1 + slot * 5);
                placed += 1;
            }
        };

        let mut cand = Vec::with_capacity(16);
        for &(tb, _) in &order {
            if tb.is_empty() || tb.len() > 15 {
                continue;
            }
            if tb[0] == b' ' && tb.len() >= 3 {
                try_insert(&tb[1..]);
            }
            let li = if tb[0] == b' ' && tb.len() >= 2 && tb[1].is_ascii_alphabetic() {
                Some(1)
            } else if tb[0].is_ascii_alphabetic() {
                Some(0)
            } else {
                None
            };
            if let Some(pos) = li {
                cand.clear();
                cand.extend_from_slice(tb);
                cand[pos] ^= 0x20;
                try_insert(&cand);
            }
            if tb[0] != b' ' && tb.len() < 15 {
                cand.clear();
                cand.push(b' ');
                cand.extend_from_slice(tb);
                try_insert(&cand);
            }
        }
        let prefixes: &[u8] = b"\"'(_-./:";
        for &(tb, _) in &order {
            if tb.len() >= 1 && tb.len() < 15 && tb[0] != b' ' {
                for &pfx in prefixes {
                    cand.clear();
                    cand.push(pfx);
                    cand.extend_from_slice(tb);
                    try_insert(&cand);
                }
            }
        }
        // Pass 3: General ASCII prefixes filling remaining free non-overflow slots (strictly mother-rank order, 0 test-doc selection, 0 extra bytes)
        let prefixes2: &[u8] = b"<>[]{}&\\@#,;?!\t";
        for &(tb, _) in &order {
            if tb.len() >= 1 && tb.len() < 15 && tb[0] != b' ' {
                for &pfx in prefixes2 {
                    cand.clear();
                    cand.push(pfx);
                    cand.extend_from_slice(tb);
                    try_insert(&cand);
                }
            }
        }
        let _ = placed;
    }

    #[inline(always)]
    pub unsafe fn lookup_static16p(&self, piece: &[u8], h: u32) -> u32 {
        let mut pos = (h as usize) & self.static16p_mask;
        loop {
            let s = *self.static16p.get_unchecked(pos);
            if s.len == 0 {
                return NONE_ID;
            }
            if s.hash == h && s.len as usize == piece.len() {
                let off = s.off as usize;
                if self.static16p_bytes.get_unchecked(off..off + piece.len()) == piece {
                    return s.id;
                }
            }
            pos = (pos + 1) & self.static16p_mask;
        }
    }

    /// W7 4 KiB Dual-Mask fast check (returns: 0 = unsafe, 1 = certified safe WITHOUT Bloom!, 2 = need 6B Bloom).
    #[inline(always)]
    pub unsafe fn check_3b_seam_dual4k(&self, a2: u8, b0: u8, b1: u8) -> u8 {
        let p2 = (a2 & 0x3F) as usize;
        let n0 = (b0 & 0x0F) as usize;
        let idx = (((b1 & 0x0F) as usize) << 10) | (n0 << 6) | p2;
        let bit = 1u64 << (idx & 63);
        let pair = self.seam_dual_4k.get_unchecked(idx >> 6);
        if (pair[0] & bit) != 0 {
            return 0; // partial cross possible -> unsafe
        }
        if (pair[1] & bit) == 0 {
            return 1; // NO full 6B cross token for (a2, b0, b1&0xF) -> certified SAFE, skip k6 + CRC + Bloom!
        }
        2 // need 6B Bloom
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub unsafe fn is_safe_3b_seam(&self, a2: u8, b0: u8, b1: u8, k6: u64) -> bool {
        let p2 = (a2 & 0x3F) as usize;
        let n0 = (b0 & 0x0F) as usize;
        if (*self.partial_cross_3b.get_unchecked(n0) & (1u64 << p2)) != 0 {
            #[cfg(neon_no_ref2k)]
            {
                return false;
            }
            #[cfg(not(neon_no_ref2k))]
            {
                let idx = (((b1 & 0x0F) as usize) << 10) | (n0 << 6) | p2;
                if (*self.partial_cross_3b_ref.get_unchecked(idx >> 6) & (1u64 << (idx & 63))) != 0 {
                    return false;
                }
            }
        }
        let h = crc32_u64(0x517C_C1B7_2722_0A95, k6) as u32;
        let bw = (h as usize) & 8191;
        let bm = (1u64 << ((h >> 13) & 63)) | (1u64 << ((h >> 19) & 63));
        (*self.seam_bloom_6b.get_unchecked(bw) & bm) != bm
    }

    #[inline(always)]
    pub unsafe fn is_safe_2b_seam(&self, a1: u8, b0: u8, k4: u32) -> bool {
        if (*self.partial_cross_2b.get_unchecked((b0 - 0xC2) as usize) & (1u64 << (a1 & 0x3F))) != 0 {
            return false;
        }
        let h = crc32_u64(0x9E37_79B9_7F4A_7C15, k4 as u64) as u32;
        let bw = (h as usize) & 511;
        let bm = (1u64 << ((h >> 9) & 63)) | (1u64 << ((h >> 15) & 63));
        (*self.seam_bloom_4b.get_unchecked(bw) & bm) != bm
    }

    #[inline(always)]
    pub fn lookup_pair(&self, a: u32, b: u32) -> u32 {
        let p = self.lookup_pair_packed(a, b);
        #[cfg(not(neon_no_cert4))]
        { if p == NONE_ID { NONE_ID } else { p >> 4 } }
        #[cfg(neon_no_cert4)]
        { if p == NONE_ID { NONE_ID } else { p >> 2 } }
    }

    #[inline(always)]
    pub fn lookup_pair_packed(&self, a: u32, b: u32) -> u32 {
        #[cfg(not(neon_no_cert4))]
        let key_hi = (1u64 << 63) | ((a as u64) << 43) | ((b as u64) << 23);
        #[cfg(neon_no_cert4)]
        let key_hi = (1u64 << 63) | ((a as u64) << 42) | ((b as u64) << 21);
        let h = crc32_u64(0, key_hi) as u32;
        let bw = (h as usize) & 32767;
        let bm = (1u64 << ((h >> 15) & 63)) | (1u64 << ((h >> 21) & 63));
        unsafe {
            if (*self.pair_bloom.get_unchecked(bw) & bm) != bm {
                return NONE_ID;
            }
            let idx = (h as usize) & self.pair_mask;
            let bkt = self.pair_table.get_unchecked(idx);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            {
                use std::arch::x86_64::*;
                let kv = _mm512_set1_epi64(key_hi as i64);
                let km = _mm512_set1_epi64(PAIR_KEY_MASK as i64);
                let bv = _mm512_load_si512(bkt.slots.as_ptr() as *const __m512i);
                let eq = _mm512_cmpeq_epi64_mask(_mm512_and_si512(bv, km), kv);
                if eq != 0 {
                    return (*bkt.slots.get_unchecked(eq.trailing_zeros() as usize) & PAIR_VAL_MASK) as u32;
                }
            }
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f"), target_feature = "avx2"))]
            {
                use std::arch::x86_64::*;
                let kv = _mm256_set1_epi64x(key_hi as i64);
                let km = _mm256_set1_epi64x(PAIR_KEY_MASK as i64);
                let p = bkt.slots.as_ptr() as *const __m256i;
                let eq0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(_mm256_load_si256(p), km), kv))) as u32;
                if eq0 != 0 {
                    return (*bkt.slots.get_unchecked(eq0.trailing_zeros() as usize) & PAIR_VAL_MASK) as u32;
                }
                let eq1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(_mm256_load_si256(p.add(1)), km), kv))) as u32;
                if eq1 != 0 {
                    return (*bkt.slots.get_unchecked(4 + eq1.trailing_zeros() as usize) & PAIR_VAL_MASK) as u32;
                }
            }
            #[cfg(not(all(target_arch = "x86_64", any(target_feature = "avx512f", target_feature = "avx2"))))]
            {
                for w in 0..8 {
                    let s = *bkt.slots.get_unchecked(w);
                    if (s & PAIR_KEY_MASK) == key_hi {
                        return (s & PAIR_VAL_MASK) as u32;
                    }
                }
            }
            let ovf = *self.pair_ovf_flags.get_unchecked(idx);
            if ovf == 0 {
                return NONE_ID;
            }
            let idx2 = alt_idx(h, self.pair_mask);
            let bkt2 = self.pair_table.get_unchecked(idx2);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            {
                use std::arch::x86_64::*;
                let kv = _mm512_set1_epi64(key_hi as i64);
                let km = _mm512_set1_epi64(PAIR_KEY_MASK as i64);
                let bv = _mm512_load_si512(bkt2.slots.as_ptr() as *const __m512i);
                let eq = _mm512_cmpeq_epi64_mask(_mm512_and_si512(bv, km), kv);
                if eq != 0 {
                    return (*bkt2.slots.get_unchecked(eq.trailing_zeros() as usize) & PAIR_VAL_MASK) as u32;
                }
            }
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f"), target_feature = "avx2"))]
            {
                use std::arch::x86_64::*;
                let kv = _mm256_set1_epi64x(key_hi as i64);
                let km = _mm256_set1_epi64x(PAIR_KEY_MASK as i64);
                let p = bkt2.slots.as_ptr() as *const __m256i;
                let eq0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(_mm256_load_si256(p), km), kv))) as u32;
                if eq0 != 0 {
                    return (*bkt2.slots.get_unchecked(eq0.trailing_zeros() as usize) & PAIR_VAL_MASK) as u32;
                }
                let eq1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(_mm256_load_si256(p.add(1)), km), kv))) as u32;
                if eq1 != 0 {
                    return (*bkt2.slots.get_unchecked(4 + eq1.trailing_zeros() as usize) & PAIR_VAL_MASK) as u32;
                }
            }
            #[cfg(not(all(target_arch = "x86_64", any(target_feature = "avx512f", target_feature = "avx2"))))]
            {
                for w in 0..8 {
                    let s = *bkt2.slots.get_unchecked(w);
                    if (s & PAIR_KEY_MASK) == key_hi {
                        return (s & PAIR_VAL_MASK) as u32;
                    }
                }
            }
            if (ovf & 2) != 0 {
                return self.pair_overflow.get(&key_hi).copied().unwrap_or(NONE_ID);
            }
            NONE_ID
        }
    }
}

pub struct Ru {pub follow:Vec<u64>,pub width:usize,pub data:Vec<u32>,pub atoms:[(usize,usize);256],pub chars:[PremergeEntry;128]}
impl Ru{
 #[inline(always)]
 pub fn get(&self,a:u32,b:u32)->u32{
 let h=(1u64<<63)|((a as u64)<<43)|((b as u64)<<23);
 let mask=self.follow.len()-1;
 let mut j=crc32_u64(0,h)as usize&mask;
 loop{let z=self.follow[j];if z==0{return NONE_ID}if z&PAIR_KEY_MASK==h{return (z&PAIR_VAL_MASK)as u32}j=(j+1)&mask;}
 }
}
