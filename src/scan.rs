// scan.rs (neon_v2): Branchless AVX-512BW 64B ends_mask + vpcompressd scanner + zero-reload UTF-8 loop
use crate::model::PatternKind;
use crate::uprop_data::*;

#[inline(always)]
fn decode_utf8(s: &[u8], pos: usize) -> (u32, usize) {
    let b0 = unsafe { *s.get_unchecked(pos) };
    if b0 < 0x80 {
        return (b0 as u32, 1);
    }
    let rem = s.len() - pos;
    if b0 < 0xC2 || rem < 2 {
        return (0xFFFD, 1);
    }
    let b1 = unsafe { *s.get_unchecked(pos + 1) };
    if (b1 & 0xC0) != 0x80 {
        return (0xFFFD, 1);
    }
    if b0 < 0xE0 {
        return ((((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32), 2);
    }
    if rem < 3 {
        return (0xFFFD, 1);
    }
    let b2 = unsafe { *s.get_unchecked(pos + 2) };
    if (b2 & 0xC0) != 0x80 {
        return (0xFFFD, 1);
    }
    if b0 < 0xF0 {
        let cp = (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
        if cp < 0x800 || (0xD800..=0xDFFF).contains(&cp) {
            return (0xFFFD, 1);
        }
        return (cp, 3);
    }
    if b0 > 0xF4 || rem < 4 {
        return (0xFFFD, 1);
    }
    let b3 = unsafe { *s.get_unchecked(pos + 3) };
    if (b3 & 0xC0) != 0x80 {
        return (0xFFFD, 1);
    }
    let cp = (((b0 & 0x07) as u32) << 18)
        | (((b1 & 0x3F) as u32) << 12)
        | (((b2 & 0x3F) as u32) << 6)
        | ((b3 & 0x3F) as u32);
    if !(0x10000..=0x10FFFF).contains(&cp) {
        return (0xFFFD, 1);
    }
    (cp, 4)
}

#[inline(always)]
fn is_fast_lo_2b(b0: u8, b1: u8) -> bool {
    // Verified 100% Unicode Lo: Arabic U+0621..=U+063A (0xD8 0xA1..=0xBA) & U+0641..=U+064A (0xD9 0x81..=0x8A)
    (b0 == 0xD8 && (0xA1..=0xBA).contains(&b1)) || (b0 == 0xD9 && (0x81..=0x8A).contains(&b1))
}

#[inline(always)]
fn is_fast_lo_3b(b0: u8, b1: u8, b2: u8) -> bool {
    if (0xE5..=0xE9).contains(&b0) || (0xEB..=0xEC).contains(&b0) {
        return true;
    }
    if b0 == 0xE4 {
        return b1 >= 0xB8; // U+4E00..=U+4FFF
    }
    if b0 == 0xEA {
        return b1 >= 0xB0; // U+AC00..=U+AFFF (Hangul)
    }
    if b0 == 0xED {
        return b1 < 0x9E || (b1 == 0x9E && b2 <= 0xA3); // U+D000..=U+D7A3 (Hangul)
    }
    if b0 == 0xE3 {
        let off = (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
        return (0x41..=0x96).contains(&off) || (0xA1..=0xFA).contains(&off); // Hiragana + Katakana
    }
    false
}

#[inline(always)]
fn atom(s: &[u8], pos: usize) -> (u8, u32, usize) {
    let b0 = unsafe { *s.get_unchecked(pos) };
    if b0 < 0x80 {
        let cls = unsafe { *UPROP_STAGE2.get_unchecked(0).get_unchecked(b0 as usize) };
        return (cls, b0 as u32, 1);
    }
    if (b0 == 0xD8 || b0 == 0xD9) && pos + 1 < s.len() {
        let b1 = unsafe { *s.get_unchecked(pos + 1) };
        if is_fast_lo_2b(b0, b1) {
            let cp = (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32);
            return (C_L | C_UPPER | C_LOWER, cp, 2);
        }
    }
    if (0xE2..=0xED).contains(&b0) && pos + 2 < s.len() {
        let b1 = unsafe { *s.get_unchecked(pos + 1) };
        let b2 = unsafe { *s.get_unchecked(pos + 2) };
        if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
            if b0 == 0xE2 {
                if b1 == 0x80 && (0x90..=0xA7).contains(&b2) {
                    let cp = 0x2000u32 | ((b2 & 0x3F) as u32);
                    return (C_P, cp, 3);
                }
            } else if is_fast_lo_3b(b0, b1, b2) {
                let cp = (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
                return (C_L | C_UPPER | C_LOWER, cp, 3);
            }
        }
    }
    let (cp, k) = decode_utf8(s, pos);
    (uprop_cp(cp), cp, k)
}

#[inline(always)]
fn base_cls(c: u8) -> u8 {
    if (c & C_NL) != 0 { 4 } else { c & C_BASE_MASK }
}

#[inline(always)]
fn run_base(s: &[u8], mut p: usize, want: u8) -> usize {
    let len = s.len();
    if want == C_L {
        while p < len {
            let b0 = unsafe { *s.get_unchecked(p) };
            if b0 < 0x80 {
                if (b0 | 32).wrapping_sub(b'a') <= 25 {
                    p += 1;
                    continue;
                }
                break;
            }
            // cl100k only. D0/D1 and D8/D9, classified by production base bits.
            if b0 & 0xf6 == 0xd0 && p + 1 < len {
                let b1 = unsafe { *s.get_unchecked(p+1) };
                if b1 & 0xc0 == 0x80 {
                    let bits = if b0 & 1 == 0 { 0xffffffff00000000u64 } else { 0xfffec000000007ffu64 };
                    if b0 >= 0xd8 && (bits >> (b1 & 63)) & 1 == 0 { break; }
                    p += 2;
                    continue;
                }
            }
            if (0xE3..=0xED).contains(&b0) && p + 2 < len {
                let b1 = unsafe { *s.get_unchecked(p + 1) };
                let b2 = unsafe { *s.get_unchecked(p + 2) };
                if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && is_fast_lo_3b(b0, b1, b2) {
                    p += 3;
                    continue;
                }
            }
            let (c, _, k) = atom(s, p);
            if base_cls(c) != C_L {
                break;
            }
            p += k;
        }
        return p;
    }
    while p < len {
        let (c, _, k) = atom(s, p);
        if base_cls(c) != want {
            break;
        }
        p += k;
    }
    p
}

#[inline(always)]
fn run_flag(s: &[u8], mut p: usize, flag: u8) -> usize {
    let len = s.len();
    while p < len {
        let b0 = unsafe { *s.get_unchecked(p) };
        if b0 < 0x80 {
            let c = unsafe { *UPROP_STAGE2.get_unchecked(0).get_unchecked(b0 as usize) };
            if (c & flag) == 0 {
                break;
            }
            p += 1;
            continue;
        }
        if (b0 == 0xD8 || b0 == 0xD9) && p + 1 < len {
            let b1 = unsafe { *s.get_unchecked(p + 1) };
            if is_fast_lo_2b(b0, b1) {
                p += 2;
                continue;
            }
        }
        if (0xE3..=0xED).contains(&b0) && p + 2 < len {
            let b1 = unsafe { *s.get_unchecked(p + 1) };
            let b2 = unsafe { *s.get_unchecked(p + 2) };
            if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && is_fast_lo_3b(b0, b1, b2) {
                p += 3;
                continue;
            }
        }
        let (c, _, k) = atom(s, p);
        if (c & flag) == 0 {
            break;
        }
        p += k;
    }
    p
}

#[inline(always)]
fn run_n13(s: &[u8], mut p: usize) -> usize {
    let len = s.len();
    for _ in 0..2 {
        if p >= len { break; }
        let (c, _, k) = atom(s, p);
        if base_cls(c) != C_N { break; }
        p += k;
    }
    p
}

#[inline(always)]
fn scan_ws(s: &[u8], pos: usize) -> usize {
    let len = s.len();
    let mut p = pos;
    let mut last_nl_end = 0usize;
    let mut prev_ws_start = pos;
    while p < len {
        let b0 = unsafe { *s.get_unchecked(p) };
        if b0 == b' ' || b0 == b'\t' || b0 == 0x0B || b0 == 0x0C {
            prev_ws_start = p;
            p += 1;
            continue;
        }
        if b0 == b'\n' || b0 == b'\r' {
            p += 1;
            last_nl_end = p;
            continue;
        }
        if b0 < 0x80 { break; }
        let (c, _, k) = atom(s, p);
        if base_cls(c) == C_WS {
            prev_ws_start = p;
            p += k;
        } else {
            break;
        }
    }
    if last_nl_end != 0 { return last_nl_end; }
    if p == len { return p; }
    if prev_ws_start > pos { prev_ws_start } else { p }
}

#[inline(always)]
fn match_contr_ci(s: &[u8], e: usize) -> usize {
    let len = s.len();
    if e + 1 >= len || unsafe { *s.get_unchecked(e) } != b'\'' {
        return e;
    }
    let p1 = e + 1;
    let b1 = unsafe { *s.get_unchecked(p1) };
    if b1 < 0x80 {
        let l1 = b1 | 32;
        if l1 == b's' || l1 == b't' || l1 == b'm' || l1 == b'd' {
            return p1 + 1;
        }
        if p1 + 1 < len {
            let b2 = unsafe { *s.get_unchecked(p1 + 1) };
            if b2 < 0x80 {
                let l2 = b2 | 32;
                if (l1 == b'r' && l2 == b'e') || (l1 == b'v' && l2 == b'e') || (l1 == b'l' && l2 == b'l') {
                    return p1 + 2;
                }
            }
        }
        return e;
    }
    let (c1, _, k1) = atom(s, p1);
    if (c1 & C_FOLD_S) != 0 { return p1 + k1; }
    e
}

#[inline(always)]
fn scan_one_cl100k<const SINGLE_DIGIT: bool>(s: &[u8], pos: usize) -> usize {
    let len = s.len();
    let (c0, cp0, k0) = atom(s, pos);
    let b0 = base_cls(c0);
    let p1 = pos + k0;

    if cp0 == b'\'' as u32 {
        let ce = match_contr_ci(s, pos);
        if ce > pos { return ce; }
    }
    if b0 == C_L { return run_base(s, p1, C_L); }
    if p1 < len && (b0 == C_P || b0 == C_WS) {
        let (c1, _, k1) = atom(s, p1);
        let b1 = base_cls(c1);
        if b1 == C_L { return run_base(s, p1 + k1, C_L); }
        if b0 == C_P {
            let mut end = run_base(s, p1, C_P);
            while end < len && matches!(unsafe { *s.get_unchecked(end) }, b'\r' | b'\n') { end += 1; }
            return end;
        }
        if cp0 == b' ' as u32 && b1 == C_P {
            let mut end = run_base(s, p1 + k1, C_P);
            while end < len && matches!(unsafe { *s.get_unchecked(end) }, b'\r' | b'\n') { end += 1; }
            return end;
        }
        return scan_ws(s, pos);
    }
    if b0 == C_N { return if SINGLE_DIGIT { p1 } else { run_n13(s, p1) }; }
    if b0 == C_P {
        let mut end = run_base(s, p1, C_P);
        while end < len && matches!(unsafe { *s.get_unchecked(end) }, b'\r' | b'\n') { end += 1; }
        return end;
    }
    scan_ws(s, pos)
}

#[inline(always)]
fn o2_case(s: &[u8], start: usize, mut cu: u8, mut k: usize) -> (usize, usize) {
    let len = s.len();
    let mut u = start;
    let mut lastlo = 0usize;
    while (cu & C_UPPER) != 0 {
        if (cu & C_LOWER) != 0 {
            u += k;
            while u < len {
                let b0 = unsafe { *s.get_unchecked(u) };
                if (b0 == 0xD8 || b0 == 0xD9) && u + 1 < len {
                    let b1 = unsafe { *s.get_unchecked(u + 1) };
                    if is_fast_lo_2b(b0, b1) {
                        u += 2;
                        continue;
                    }
                }
                if (0xE3..=0xED).contains(&b0) && u + 2 < len {
                    let b1 = unsafe { *s.get_unchecked(u + 1) };
                    let b2 = unsafe { *s.get_unchecked(u + 2) };
                    if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && is_fast_lo_3b(b0, b1, b2) {
                        u += 3;
                        continue;
                    }
                }
                break;
            }
            lastlo = u;
        } else {
            u += k;
        }
        cu = 0;
        if u < len {
            let (nc, _, nk) = atom(s, u);
            cu = nc;
            k = nk;
        }
    }
    if (cu & C_LOWER) != 0 {
        let end = run_flag(s, u + k, C_LOWER);
        return (match_contr_ci(s, end), 0);
    }
    if lastlo != 0 { return (match_contr_ci(s, lastlo), 0); }
    if u > start { return (0, match_contr_ci(s, u)); }
    (0, 0)
}

#[inline(always)]
fn scan_one_o200k(s: &[u8], pos: usize) -> usize {
    let len = s.len();
    let (c0, cp0, k0) = atom(s, pos);
    let b0 = base_cls(c0);
    let p1 = pos + k0;

    if b0 == C_P || b0 == C_WS {
        let mut l2 = 0usize;
        if p1 < len {
            let (c1, _, k1) = atom(s, p1);
            let b1 = base_cls(c1);
            if (c1 & (C_UPPER | C_LOWER)) != 0 {
                let (e1, e2) = o2_case(s, p1, c1, k1);
                if e1 != 0 { return e1; }
                l2 = e2;
            }
            if (c0 & (C_UPPER | C_LOWER)) != 0 {
                let (e1, _) = o2_case(s, pos, c0, k0);
                if e1 != 0 { return e1; }
            }
            if l2 != 0 { return l2; }
            if b0 == C_P {
                let mut end = run_base(s, p1, C_P);
                while end < len && matches!(unsafe { *s.get_unchecked(end) }, b'\r' | b'\n' | b'/') { end += 1; }
                return end;
            }
            if cp0 == b' ' as u32 && b1 == C_P {
                let mut end = run_base(s, p1 + k1, C_P);
                while end < len && matches!(unsafe { *s.get_unchecked(end) }, b'\r' | b'\n' | b'/') { end += 1; }
                return end;
            }
            return scan_ws(s, pos);
        }
        if (c0 & (C_UPPER | C_LOWER)) != 0 {
            let (e1, _) = o2_case(s, pos, c0, k0);
            if e1 != 0 { return e1; }
        }
        if b0 == C_P { return p1; }
        return scan_ws(s, pos);
    }
    if b0 == C_L {
        let (e1, e2) = o2_case(s, pos, c0, k0);
        return if e1 != 0 { e1 } else { e2 };
    }
    if b0 == C_N { return run_n13(s, p1); }
    scan_ws(s, pos)
}

// ============================================================================
// Branchless AVX-512BW 64-byte ends_mask + vpcompressd emission
// ============================================================================

#[allow(dead_code)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn emit_cuts_vpcompressd(mut cuts: u64, pos: usize, ends: &mut [u32; 256], n: &mut usize) -> usize {
    use std::arch::x86_64::*;
    if cuts == 0 {
        return pos;
    }
    let cur_n = *n;
    if cur_n + 64 <= 256 {
        let iota = _mm512_set_epi32(16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
        let base0 = _mm512_add_epi32(_mm512_set1_epi32(pos as i32), iota);
        let step16 = _mm512_set1_epi32(16);
        let ptr = ends.as_mut_ptr();

        let m0 = cuts as u16;
        let c0 = m0.count_ones() as usize;
        _mm512_mask_compressstoreu_epi32(ptr.add(cur_n) as *mut i32, m0, base0);
        let mut idx = cur_n + c0;

        let base1 = _mm512_add_epi32(base0, step16);
        let m1 = (cuts >> 16) as u16;
        let c1 = m1.count_ones() as usize;
        _mm512_mask_compressstoreu_epi32(ptr.add(idx) as *mut i32, m1, base1);
        idx += c1;

        let base2 = _mm512_add_epi32(base1, step16);
        let m2 = (cuts >> 32) as u16;
        let c2 = m2.count_ones() as usize;
        _mm512_mask_compressstoreu_epi32(ptr.add(idx) as *mut i32, m2, base2);
        idx += c2;

        let base3 = _mm512_add_epi32(base2, step16);
        let m3 = (cuts >> 48) as u16;
        let c3 = m3.count_ones() as usize;
        _mm512_mask_compressstoreu_epi32(ptr.add(idx) as *mut i32, m3, base3);
        idx += c3;

        *n = idx;
        return *ends.get_unchecked(idx - 1) as usize;
    }

    let mut idx = cur_n;
    let mut last = pos;
    while cuts != 0 && idx < 256 {
        let tz = cuts.trailing_zeros() as usize;
        last = pos + tz + 1;
        *ends.get_unchecked_mut(idx) = last as u32;
        idx += 1;
        cuts &= cuts - 1;
    }
    *n = idx;
    last
}

#[allow(dead_code)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn scan_chunk_avx512_impl<const IS_O200K: bool, const SINGLE_DIGIT: bool>(s: &[u8], mut pos: usize, ends: &mut [u32; 256]) -> (usize, usize) {
    use std::arch::x86_64::*;
    let len = s.len();
    let mut n = 0usize;

    let v_up_base = _mm512_set1_epi8(b'A' as i8);
    let v_lo_base = _mm512_set1_epi8(b'a' as i8);
    let v_dg_base = _mm512_set1_epi8(b'0' as i8);
    let v_25 = _mm512_set1_epi8(25);
    let v_9 = _mm512_set1_epi8(9);
    let v_sp = _mm512_set1_epi8(b' ' as i8);
    let v_lf = _mm512_set1_epi8(b'\n' as i8);
    let v_cr = _mm512_set1_epi8(b'\r' as i8);
    let v_tab = _mm512_set1_epi8(b'\t' as i8);
    let v_vt = _mm512_set1_epi8(0x0B);
    let v_ff = _mm512_set1_epi8(0x0C);
    let v_ap = _mm512_set1_epi8(b'\'' as i8);
    let v_sl = _mm512_set1_epi8(b'/' as i8);

    while pos < len && n < 256 {
        if pos + 64 <= len {
            let w8 = (s.as_ptr().add(pos) as *const u64).read_unaligned();
            if (w8 & 0x8080_8080_8080_8080u64) != 0 {
                while pos + 8 <= len && n < 256 {
                    let w = (s.as_ptr().add(pos) as *const u64).read_unaligned();
                    if (w & 0x8080_8080_8080_8080u64) == 0 {
                        break;
                    }
                    let e = if IS_O200K { scan_one_o200k(s, pos) } else { scan_one_cl100k::<SINGLE_DIGIT>(s, pos) };
                    *ends.get_unchecked_mut(n) = e as u32;
                    n += 1;
                    pos = e;
                }
                continue;
            }
            let v = _mm512_loadu_si512(s.as_ptr().add(pos) as *const __m512i);
            let non_ascii = _mm512_movepi8_mask(v);
            let upper = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, v_up_base), v_25);
            let lower = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, v_lo_base), v_25);
            let digit = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, v_dg_base), v_9);
            let space = _mm512_cmpeq_epi8_mask(v, v_sp);
            let nl = _mm512_cmpeq_epi8_mask(v, v_lf) | _mm512_cmpeq_epi8_mask(v, v_cr);
            let ws = space
                | _mm512_cmpeq_epi8_mask(v, v_tab)
                | _mm512_cmpeq_epi8_mask(v, v_vt)
                | _mm512_cmpeq_epi8_mask(v, v_ff);
            let apos = _mm512_cmpeq_epi8_mask(v, v_ap);
            let letter = upper | lower;
            let punct = !(letter | digit | ws | nl | non_ascii);

            // [M1] In-SIMD 3-byte UTF-8 punctuation U+2010..=U+2027 (0xE2 0x80 0x90..=0xA7):
            // Zero overhead on pure-ASCII blocks; eliminates 99.2% of non_ascii hazards on en7!
            let (u_p0, non_ascii_hz) = if non_ascii != 0 {
                let is_e2 = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(0xE2u8 as i8));
                let is_80 = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(0x80u8 as i8));
                let is_90_a7 = _mm512_cmple_epu8_mask(
                    _mm512_sub_epi8(v, _mm512_set1_epi8(0x90u8 as i8)),
                    _mm512_set1_epi8(23),
                );
                let up0 = is_e2 & (is_80 >> 1) & (is_90_a7 >> 2);
                let up_all = up0 | (up0 << 1) | (up0 << 2);
                (up0, non_ascii & !up_all)
            } else {
                (0u64, 0u64)
            };

            let d_join = if SINGLE_DIGIT {
                0u64
            } else {
                let d4 = digit & (digit >> 1) & (digit >> 2) & (digit >> 3);
                let mut d_cut = 0u64;
                if d4 != 0 {
                    let mut cur = (digit & !(digit << 1)) & d4;
                    while cur != 0 {
                        d_cut |= cur << 2;
                        cur = (cur << 3) & d4;
                    }
                }
                (digit & (digit >> 1)) & !d_cut
            };
            let w_before_n = ws & (nl >> 1);
            let nl_before_sl = if IS_O200K {
                let slash = _mm512_cmpeq_epi8_mask(v, v_sl);
                nl & (slash >> 1)
            } else {
                0
            };

            let hazard = non_ascii_hz | apos | w_before_n | nl_before_sl;
            let p_start = punct | u_p0;
            let p_end = punct | (u_p0 << 2);
            let single_p_end = (punct & !(p_end << 1) & !(space << 1))
                | ((u_p0 & !(p_end << 1) & !(space << 1)) << 2);
            if hazard == 0 && (ws & (1u64 << 63)) == 0 {
                let l_join = if IS_O200K {
                    letter & (letter >> 1) & !(lower & (upper >> 1))
                } else {
                    letter & (letter >> 1)
                };
                let no_cut = l_join
                    | u_p0
                    | (u_p0 << 1)
                    | (nl & (nl >> 1))
                    | (p_end & (p_start >> 1))
                    | (p_end & (nl >> 1))
                    | d_join
                    | (ws & (ws >> 1) & (ws >> 2))
                    | (ws & (letter >> 1))
                    | (space & (p_start >> 1))
                    | (single_p_end & (letter >> 1));

                let cuts = (!no_cut) & ((1u64 << 60) - 1);
                if cuts != 0 {
                    pos = emit_cuts_vpcompressd(cuts, pos, ends, &mut n);
                    continue;
                }
            }

            let first_hz = if hazard == 0 { 60usize } else { (hazard.trailing_zeros() as usize).saturating_sub(3) };
            if first_hz >= 8 && (ws & (7u64 << first_hz)) == 0 {
                let l_join = if IS_O200K {
                    letter & (letter >> 1) & !(lower & (upper >> 1))
                } else {
                    letter & (letter >> 1)
                };
                let no_cut = l_join
                    | u_p0
                    | (u_p0 << 1)
                    | (nl & (nl >> 1))
                    | (p_end & (p_start >> 1))
                    | (p_end & (nl >> 1))
                    | d_join
                    | (ws & (ws >> 1) & (ws >> 2))
                    | (ws & (letter >> 1))
                    | (space & (p_start >> 1))
                    | (single_p_end & (letter >> 1));
                let safe_mask = (1u64 << first_hz) - 1;
                let cuts = (!no_cut) & safe_mask;
                if cuts != 0 {
                    pos = emit_cuts_vpcompressd(cuts, pos, ends, &mut n);
                    continue;
                }
            }
            let target = if hazard != 0 {
                (pos + (hazard.trailing_zeros() as usize) + 1).min(len)
            } else {
                pos + 1
            };
            while pos < target && n < 256 {
                let e = if IS_O200K { scan_one_o200k(s, pos) } else { scan_one_cl100k::<SINGLE_DIGIT>(s, pos) };
                *ends.get_unchecked_mut(n) = e as u32;
                n += 1;
                pos = e;
            }
            continue;
        }

        let e = if IS_O200K { scan_one_o200k(s, pos) } else { scan_one_cl100k::<SINGLE_DIGIT>(s, pos) };
        *ends.get_unchecked_mut(n) = e as u32;
        n += 1;
        pos = e;
    }
    (n, pos)
}

#[allow(dead_code)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn emit_cuts_avx2_u64(mut cuts: u64, pos: usize, ends: &mut [u32; 256], n: &mut usize) -> usize {
    if cuts == 0 {
        return pos;
    }
    let mut idx = *n;
    let ptr = ends.as_mut_ptr();
    let p1 = (pos + 1) as u32;
    if idx + 64 <= 256 {
        // Fast unchecked 4x unrolled tzcnt+blsr emission
        while cuts != 0 {
            let c0 = cuts.trailing_zeros();
            *ptr.add(idx) = p1 + c0;
            cuts &= cuts - 1;
            if cuts == 0 {
                idx += 1;
                break;
            }
            let c1 = cuts.trailing_zeros();
            *ptr.add(idx + 1) = p1 + c1;
            cuts &= cuts - 1;
            if cuts == 0 {
                idx += 2;
                break;
            }
            let c2 = cuts.trailing_zeros();
            *ptr.add(idx + 2) = p1 + c2;
            cuts &= cuts - 1;
            if cuts == 0 {
                idx += 3;
                break;
            }
            let c3 = cuts.trailing_zeros();
            *ptr.add(idx + 3) = p1 + c3;
            cuts &= cuts - 1;
            idx += 4;
        }
        *n = idx;
        return *ptr.add(idx - 1) as usize;
    }
    let mut last = pos;
    while cuts != 0 && idx < 256 {
        let tz = cuts.trailing_zeros() as usize;
        last = pos + tz + 1;
        *ptr.add(idx) = last as u32;
        idx += 1;
        cuts &= cuts - 1;
    }
    *n = idx;
    last
}

// [M3] Zero-Spill 8-YMM 64B Dual-Vector AVX2 Scanner + [M1] In-SIMD 3B UTF-8 Punctuation
#[allow(dead_code)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_chunk_avx2_impl<const IS_O200K: bool, const SINGLE_DIGIT: bool>(s: &[u8], mut pos: usize, ends: &mut [u32; 256]) -> (usize, usize) {
    use std::arch::x86_64::*;
    let len = s.len();
    let mut n = 0usize;

    // Only 8 live YMM constants => 8 free YMM registers => zero stack spills!
    let v_sp = _mm256_set1_epi8(b' ' as i8);          // 0x20 (also used for lowercase OR!)
    let v_lo_off = _mm256_set1_epi8((b'a'.wrapping_add(128)) as i8);
    let v_dg_off = _mm256_set1_epi8((b'0'.wrapping_add(128)) as i8);
    let v_ws_off = _mm256_set1_epi8((0x09u8.wrapping_add(128)) as i8); // contiguous 0x09..=0x0D!
    let v_26_lim = _mm256_set1_epi8(-102i8);          // -128 + 26
    let v_10_lim = _mm256_set1_epi8(-118i8);          // -128 + 10
    let v_5_lim = _mm256_set1_epi8(-123i8);           // -128 + 5
    let v_ap = _mm256_set1_epi8(b'\'' as i8);

    while pos < len && n < 256 {
        if pos + 64 <= len {
            let w8 = (s.as_ptr().add(pos) as *const u64).read_unaligned();
            if (w8 & 0x8080_8080_8080_8080u64) != 0 {
                while pos + 8 <= len && n < 256 {
                    let w = (s.as_ptr().add(pos) as *const u64).read_unaligned();
                    if (w & 0x8080_8080_8080_8080u64) == 0 {
                        break;
                    }
                    let e = if IS_O200K { scan_one_o200k(s, pos) } else { scan_one_cl100k::<SINGLE_DIGIT>(s, pos) };
                    *ends.get_unchecked_mut(n) = e as u32;
                    n += 1;
                    pos = e;
                }
                continue;
            }
            let p0 = s.as_ptr().add(pos) as *const __m256i;
            let v0 = _mm256_loadu_si256(p0);
            let v1 = _mm256_loadu_si256(p0.add(1));

            let na0 = _mm256_movemask_epi8(v0) as u32;
            let na1 = _mm256_movemask_epi8(v1) as u32;
            let non_ascii = (na0 as u64) | ((na1 as u64) << 32);

            let let0 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v_26_lim, _mm256_sub_epi8(_mm256_or_si256(v0, v_sp), v_lo_off))) as u32;
            let let1 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v_26_lim, _mm256_sub_epi8(_mm256_or_si256(v1, v_sp), v_lo_off))) as u32;
            let letter = (let0 as u64) | ((let1 as u64) << 32);

            let dg0 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v_10_lim, _mm256_sub_epi8(v0, v_dg_off))) as u32;
            let dg1 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v_10_lim, _mm256_sub_epi8(v1, v_dg_off))) as u32;
            let digit = (dg0 as u64) | ((dg1 as u64) << 32);

            let sp0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_sp)) as u32;
            let sp1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_sp)) as u32;
            let space = (sp0 as u64) | ((sp1 as u64) << 32);

            // Contiguous 0x09..=0x0D captures \t, \n, \v, \f, \r in 1 range check!
            let cw0 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v_5_lim, _mm256_sub_epi8(v0, v_ws_off))) as u32;
            let cw1 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v_5_lim, _mm256_sub_epi8(v1, v_ws_off))) as u32;
            let ctrl_ws_nl = (cw0 as u64) | ((cw1 as u64) << 32);

            let nl = if ctrl_ws_nl != 0 {
                let v_lf = _mm256_set1_epi8(b'\n' as i8);
                let v_cr = _mm256_set1_epi8(b'\r' as i8);
                let nl0 = _mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(v0, v_lf), _mm256_cmpeq_epi8(v0, v_cr))) as u32;
                let nl1 = _mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(v1, v_lf), _mm256_cmpeq_epi8(v1, v_cr))) as u32;
                (nl0 as u64) | ((nl1 as u64) << 32)
            } else {
                0u64
            };
            let ws = space | (ctrl_ws_nl & !nl);

            let ap0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_ap)) as u32;
            let ap1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_ap)) as u32;
            let apos = (ap0 as u64) | ((ap1 as u64) << 32);

            let punct = !(letter | digit | ws | nl | non_ascii);

            // [M1] In-SIMD 3-byte UTF-8 punctuation U+2010..=U+2027 (0xE2 0x80 0x90..=0xA7)
            let (u_p0, non_ascii_hz) = if non_ascii != 0 {
                let v_e2 = _mm256_set1_epi8(0xE2u8 as i8);
                let v_80 = _mm256_set1_epi8(0x80u8 as i8);
                let v_90_off = _mm256_set1_epi8((0x90u8.wrapping_add(128)) as i8);
                let v_24_lim = _mm256_set1_epi8(-104i8); // -128 + 24
                let e2 = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_e2)) as u32 as u64)
                    | ((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_e2)) as u32 as u64) << 32);
                let b80 = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_80)) as u32 as u64)
                    | ((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_80)) as u32 as u64) << 32);
                let b90 = (_mm256_movemask_epi8(_mm256_cmpgt_epi8(v_24_lim, _mm256_sub_epi8(v0, v_90_off))) as u32 as u64)
                    | ((_mm256_movemask_epi8(_mm256_cmpgt_epi8(v_24_lim, _mm256_sub_epi8(v1, v_90_off))) as u32 as u64) << 32);
                let up0 = e2 & (b80 >> 1) & (b90 >> 2);
                let up_all = up0 | (up0 << 1) | (up0 << 2);
                (up0, non_ascii & !up_all)
            } else {
                (0u64, 0u64)
            };

            let d_join = if SINGLE_DIGIT {
                0u64
            } else {
                let d4 = digit & (digit >> 1) & (digit >> 2) & (digit >> 3);
                let mut d_cut = 0u64;
                if d4 != 0 {
                    let mut cur = (digit & !(digit << 1)) & d4;
                    while cur != 0 {
                        d_cut |= cur << 2;
                        cur = (cur << 3) & d4;
                    }
                }
                (digit & (digit >> 1)) & !d_cut
            };
            let w_before_n = ws & (nl >> 1);
            let nl_before_sl = if IS_O200K && nl != 0 {
                let v_sl = _mm256_set1_epi8(b'/' as i8);
                let sl0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_sl)) as u32;
                let sl1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_sl)) as u32;
                nl & (((sl0 as u64) | ((sl1 as u64) << 32)) >> 1)
            } else {
                0u64
            };

            let l_join = if IS_O200K {
                let lo0 = _mm256_movemask_epi8(_mm256_slli_epi16(v0, 2)) as u32;
                let lo1 = _mm256_movemask_epi8(_mm256_slli_epi16(v1, 2)) as u32;
                let lower = letter & ((lo0 as u64) | ((lo1 as u64) << 32));
                let upper = letter & !lower;
                letter & (letter >> 1) & !(lower & (upper >> 1))
            } else {
                letter & (letter >> 1)
            };

            let hazard = non_ascii_hz | apos | w_before_n | nl_before_sl;
            let p_start = punct | u_p0;
            let p_end = punct | (u_p0 << 2);
            let single_p_end = (punct & !(p_end << 1) & !(space << 1))
                | ((u_p0 & !(p_end << 1) & !(space << 1)) << 2);
            let no_cut = l_join
                | u_p0
                | (u_p0 << 1)
                | (nl & (nl >> 1))
                | (p_end & (p_start >> 1))
                | (p_end & (nl >> 1))
                | d_join
                | (ws & (ws >> 1) & (ws >> 2))
                | (ws & (letter >> 1))
                | (space & (p_start >> 1))
                | (single_p_end & (letter >> 1));

            if hazard == 0 && (ws & (1u64 << 63)) == 0 {
                let cuts = (!no_cut) & ((1u64 << 60) - 1);
                if cuts != 0 {
                    pos = emit_cuts_avx2_u64(cuts, pos, ends, &mut n);
                    continue;
                }
            }

            let first_hz = if hazard == 0 { 60usize } else { (hazard.trailing_zeros() as usize).saturating_sub(3) };
            if first_hz >= 8 && (ws & (7u64 << first_hz)) == 0 {
                let safe_mask = (1u64 << first_hz) - 1;
                let cuts = (!no_cut) & safe_mask;
                if cuts != 0 {
                    pos = emit_cuts_avx2_u64(cuts, pos, ends, &mut n);
                    continue;
                }
            }

            let target = if hazard != 0 {
                (pos + (hazard.trailing_zeros() as usize) + 1).min(len)
            } else {
                pos + 1
            };
            while pos < target && n < 256 {
                let e = if IS_O200K { scan_one_o200k(s, pos) } else { scan_one_cl100k::<SINGLE_DIGIT>(s, pos) };
                *ends.get_unchecked_mut(n) = e as u32;
                n += 1;
                pos = e;
            }
            continue;
        }

        let e = if IS_O200K { scan_one_o200k(s, pos) } else { scan_one_cl100k::<SINGLE_DIGIT>(s, pos) };
        *ends.get_unchecked_mut(n) = e as u32;
        n += 1;
        pos = e;
    }
    (n, pos)
}

/// Route A (Direct Certified Bitmap Delivery):
/// Runs the exact same AVX2 64-byte classifier and production-semantic certification as `scan_chunk_avx2_impl`,
/// but delivers certified cut bitmasks directly to `on_mask(block_base, cuts_mask)` with ZERO `ends[]` writes/reads!
/// Uses `pos + 68 <= len` so every certified cut (bit <= 59, end <= pos + 60) guarantees `ps + 8 <= len`
/// for safe unaligned 8-byte loads without any per-piece `fast_batch` branch.
pub trait BitmapConsumer {
    unsafe fn separator(&mut self,e:usize,_cp:u32){self.on_single(e)}
    unsafe fn decimal(&mut self,e:usize,_k:usize){self.on_single(e)}
    unsafe fn on_mask(&mut self, base: usize, cuts: u64);
    unsafe fn on_single(&mut self, end: usize);
}

#[allow(dead_code)]
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw"), target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
pub unsafe fn scan_avx2_with_consumer<const IS_O200K: bool, const SINGLE_DIGIT: bool, C: BitmapConsumer>(
    s: &[u8],
    consumer: &mut C,
) {
    use std::arch::x86_64::*;
    let len = s.len();
    let mut pos = 0usize;

    let v_sp = _mm256_set1_epi8(0x20);
    let v_lo_off = _mm256_set1_epi8((b'a'.wrapping_add(128)) as i8);
    let v_26_lim = _mm256_set1_epi8(-102i8);
    let v_dg_off = _mm256_set1_epi8((b'0'.wrapping_add(128)) as i8);
    let v_10_lim = _mm256_set1_epi8(-118i8);
    let v_ws_off = _mm256_set1_epi8((0x09u8.wrapping_add(128)) as i8);
    let v_5_lim = _mm256_set1_epi8(-123i8);
    let v_ap = _mm256_set1_epi8(b'\'' as i8);

    while pos < len {
        if pos + 75 <= len {
            let w8 = (s.as_ptr().add(pos) as *const u64).read_unaligned();
            let hi8=w8 & 0x8080_8080_8080_8080u64;
            let lead=(w8 >> (hi8.trailing_zeros() & 56)) as u8;
            if hi8!=0 && !matches!(lead,0xc2|0xc3|0xe2|0xef) {
                while pos + 8 <= len {
                    let w = (s.as_ptr().add(pos) as *const u64).read_unaligned();
                    if (w & 0x8080_8080_8080_8080u64) == 0 {
                        break;
                    }
                    if !SINGLE_DIGIT && (w as u8).is_ascii_digit(){
                        let mut k=(w as u8-48) as usize;
                        let mut n=1;
                        if ((w>>8) as u8).is_ascii_digit(){
                            k=k*10+((w>>8) as u8-48) as usize;n=2;
                            if ((w>>16) as u8).is_ascii_digit(){
                                k=100+k*10+((w>>16) as u8-48) as usize;n=3;
                            }
                        }
                        let (cls,cp,step)=atom(s,pos+n);
                        if n==3 || base_cls(cls)!=C_N{
                            pos+=n;consumer.decimal(pos,k);
                            if base_cls(cls)==C_P && pos+step<len && s[pos+step].is_ascii_digit(){
                                pos+=step;consumer.separator(pos,cp);
                            }
                            continue;
                        }
                    }
                    let e = if IS_O200K { scan_one_o200k(s, pos) } else { scan_one_cl100k::<SINGLE_DIGIT>(s, pos) };
                    consumer.on_single(e);
                    pos = e;
                }
                continue;
            }
            let p0 = s.as_ptr().add(pos) as *const __m256i;
            let v0 = _mm256_loadu_si256(p0);
            let v1 = _mm256_loadu_si256(p0.add(1));

            let na0 = _mm256_movemask_epi8(v0) as u32;
            let na1 = _mm256_movemask_epi8(v1) as u32;
            let non_ascii = (na0 as u64) | ((na1 as u64) << 32);

            let let0 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v_26_lim, _mm256_sub_epi8(_mm256_or_si256(v0, v_sp), v_lo_off))) as u32;
            let let1 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v_26_lim, _mm256_sub_epi8(_mm256_or_si256(v1, v_sp), v_lo_off))) as u32;
            let letter = (let0 as u64) | ((let1 as u64) << 32);

            let dg0 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v_10_lim, _mm256_sub_epi8(v0, v_dg_off))) as u32;
            let dg1 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v_10_lim, _mm256_sub_epi8(v1, v_dg_off))) as u32;
            let digit = (dg0 as u64) | ((dg1 as u64) << 32);

            let sp0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_sp)) as u32;
            let sp1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_sp)) as u32;
            let space = (sp0 as u64) | ((sp1 as u64) << 32);

            let cw0 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v_5_lim, _mm256_sub_epi8(v0, v_ws_off))) as u32;
            let cw1 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v_5_lim, _mm256_sub_epi8(v1, v_ws_off))) as u32;
            let ctrl_ws_nl = (cw0 as u64) | ((cw1 as u64) << 32);

            let nl = if ctrl_ws_nl != 0 {
                let v_lf = _mm256_set1_epi8(b'\n' as i8);
                let v_cr = _mm256_set1_epi8(b'\r' as i8);
                let nl0 = _mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(v0, v_lf), _mm256_cmpeq_epi8(v0, v_cr))) as u32;
                let nl1 = _mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(v1, v_lf), _mm256_cmpeq_epi8(v1, v_cr))) as u32;
                (nl0 as u64) | ((nl1 as u64) << 32)
            } else {
                0u64
            };
            let ws = space | (ctrl_ws_nl & !nl);

            let ap0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_ap)) as u32;
            let ap1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_ap)) as u32;
            let apos = (ap0 as u64) | ((ap1 as u64) << 32);

            let punct = !(letter | digit | ws | nl | non_ascii);

            let (u_p0, up2, c3_lo, non_ascii_hz) = if non_ascii != 0 {
                let up0 = (((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0,_mm256_set1_epi8(0xe2u8 as i8))) as u32 as u64)
             | ((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1,_mm256_set1_epi8(0xe2u8 as i8))) as u32 as u64)<<32)) & (((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0,_mm256_set1_epi8(0x80u8 as i8))) as u32 as u64)
             | ((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1,_mm256_set1_epi8(0x80u8 as i8))) as u32 as u64)<<32)) >> 1) & ((((_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(-99i8),_mm256_sub_epi8(v0,_mm256_set1_epi8(11i8)))) as u32 as u64)
             | ((_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(-99i8),_mm256_sub_epi8(v1,_mm256_set1_epi8(11i8)))) as u32 as u64)<<32)) | ((_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(-112i8),_mm256_sub_epi8(v0,_mm256_set1_epi8(48i8)))) as u32 as u64)
             | ((_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(-112i8),_mm256_sub_epi8(v1,_mm256_set1_epi8(48i8)))) as u32 as u64)<<32))) >> 2)) | (((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0,_mm256_set1_epi8(0xefu8 as i8))) as u32 as u64)
             | ((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1,_mm256_set1_epi8(0xefu8 as i8))) as u32 as u64)<<32)) & (((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0,_mm256_set1_epi8(0xbbu8 as i8))) as u32 as u64)
             | ((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1,_mm256_set1_epi8(0xbbu8 as i8))) as u32 as u64)<<32))>>1) & (((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0,_mm256_set1_epi8(0xbfu8 as i8))) as u32 as u64)
             | ((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1,_mm256_set1_epi8(0xbfu8 as i8))) as u32 as u64)<<32))>>2));
                let short = ((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0,_mm256_set1_epi8(0xc2u8 as i8))) as u32 as u64)
             | ((_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1,_mm256_set1_epi8(0xc2u8 as i8))) as u32 as u64)<<32)) & (((_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(-121i8),_mm256_sub_epi8(v0,_mm256_set1_epi8(43i8)))) as u32 as u64)
             | ((_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(-121i8),_mm256_sub_epi8(v1,_mm256_set1_epi8(43i8)))) as u32 as u64)<<32))>>1);
                // Lowercase Western European UTF-8 letters: 0xC3 followed by 0x9F..=0xBF except 0xB7 (÷)
                let v_c3 = _mm256_set1_epi8(0xC3u8 as i8);
                let v_gt9e = _mm256_set1_epi8(-98i8);
                let v_ltc0 = _mm256_set1_epi8(-64i8);
                let v_b7 = _mm256_set1_epi8(0xB7u8 as i8);
                let c3_l0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_c3)) as u32;
                let c3_l1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_c3)) as u32;
                let c3_lead = (c3_l0 as u64) | ((c3_l1 as u64) << 32);
                let c3_c0 = _mm256_movemask_epi8(_mm256_andnot_si256(
                    _mm256_cmpeq_epi8(v0, v_b7),
                    _mm256_and_si256(_mm256_cmpgt_epi8(v0, v_gt9e), _mm256_cmpgt_epi8(v_ltc0, v0)),
                )) as u32;
                let c3_c1 = _mm256_movemask_epi8(_mm256_andnot_si256(
                    _mm256_cmpeq_epi8(v1, v_b7),
                    _mm256_and_si256(_mm256_cmpgt_epi8(v1, v_gt9e), _mm256_cmpgt_epi8(v_ltc0, v1)),
                )) as u32;
                let c3_cont = (c3_c0 as u64) | ((c3_c1 as u64) << 32);
                let c3_lo = c3_lead & (c3_cont >> 1);
                let up_all = up0 | (up0 << 1) | (up0 << 2) | short | (short<<1) | c3_lo | (c3_lo << 1);
                (up0,short,c3_lo,non_ascii & !up_all)
            } else { (0u64,0u64,0u64,0u64) };
            let c3_all = c3_lo | (c3_lo << 1);
            let letter_all = letter | c3_all;

            let d_join = if SINGLE_DIGIT {
                0u64
            } else {
                let d4 = digit & (digit >> 1) & (digit >> 2) & (digit >> 3);
                let mut d_cut = 0u64;
                if d4 != 0 {
                    let mut cur = (digit & !(digit << 1)) & d4;
                    while cur != 0 {
                        d_cut |= cur << 2;
                        cur = (cur << 3) & d4;
                    }
                }
                (digit & (digit >> 1)) & !d_cut
            };
            let w_before_n = ws & (nl >> 1);
            let nl_before_sl = if IS_O200K && nl != 0 {
                let v_sl = _mm256_set1_epi8(b'/' as i8);
                let sl0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_sl)) as u32;
                let sl1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_sl)) as u32;
                nl & (((sl0 as u64) | ((sl1 as u64) << 32)) >> 1)
            } else {
                0u64
            };

            let l_join = if IS_O200K {
                let lo0 = _mm256_movemask_epi8(_mm256_slli_epi16(v0, 2)) as u32;
                let lo1 = _mm256_movemask_epi8(_mm256_slli_epi16(v1, 2)) as u32;
                let lower = letter & ((lo0 as u64) | ((lo1 as u64) << 32));
                let upper = letter & !lower;
                let lower_all = lower | c3_all;
                letter_all & (letter_all >> 1) & !(lower_all & (upper >> 1))
            } else {
                letter_all & (letter_all >> 1)
            };

            // First retain apostrophes whose next lane could begin a contraction (unconditional: never dropped by Cargo).
            let apos = apos & ((letter >> 1) | (1u64 << 63));

            // Eliminate exact non-contraction apostrophes and certify window-local 's/'t/'m/'d + space.
            let mut verified_contr = 0u64;
            let mut contr_join_prev = 0u64;
            let mut pending_apos = apos;
            while pending_apos != 0 {
                let j = pending_apos.trailing_zeros() as usize;
                pending_apos &= pending_apos - 1;
                if j + 1 >= 64 { continue; }
                let suffix = *s.get_unchecked(pos + j + 1);
                let suffix_fold = suffix | 32;
                if !matches!(suffix_fold, b's' | b't' | b'm' | b'd' | b'r' | b'v' | b'l') {
                    verified_contr |= 1u64 << j;
                    continue;
                }
                if j + 2 >= 64 { continue; }
                let tail = *s.get_unchecked(pos + j + 2);
                let tail_fold = tail | 32;
                if (suffix_fold == b'r' || suffix_fold == b'v') && tail_fold != b'e' {
                    verified_contr |= 1u64 << j;
                    continue;
                }
                if suffix_fold == b'l' && tail_fold != b'l' {
                    verified_contr |= 1u64 << j;
                    continue;
                }
                if j == 0 { continue; }
                let prev = *s.get_unchecked(pos + j - 1);
                let prior_ok = if IS_O200K {
                    prev.is_ascii_lowercase()
                } else {
                    prev.is_ascii_alphabetic()
                };
                if prior_ok && (suffix_fold == b's' || suffix_fold == b't'
                    || suffix_fold == b'm' || suffix_fold == b'd') && tail == b' ' {
                    verified_contr |= 1u64 << j;
                    if IS_O200K { contr_join_prev |= 1u64 << (j - 1); }
                }
            }
            let apos = apos & !verified_contr;
            let hazard = non_ascii_hz | apos | w_before_n | nl_before_sl;
            let p_start = punct | u_p0 | up2;
            let p_end = punct | (u_p0 << 2) | (up2 << 1);
            let single_p_end = (punct & !(p_end << 1) & !(space << 1))
                | ((u_p0 & !(p_end << 1) & !(space << 1)) << 2)
                | ((up2 & !(p_end << 1) & !(space << 1)) << 1);
            let no_cut = l_join | up2
                | u_p0
                | (u_p0 << 1)
                | (nl & (nl >> 1))
                | (p_end & (p_start >> 1))
                | (p_end & (nl >> 1))
                | d_join
                | (ws & (ws >> 1) & (ws >> 2))
                | (ws & (letter_all >> 1))
                | (space & (p_start >> 1))
                | (single_p_end & (letter_all >> 1))
                | contr_join_prev;

            // Exclude an unfinished whitespace run and its preceding lane.
            #[cfg(trim)]
            if hazard==0 && ws>>63!=0 { 
                let keep = (u64::MAX >> ws.leading_ones().min(63)) >> 2;
                let cuts = !no_cut & keep & ((1u64<<60)-1);
                if cuts!=0 {
                    let last = 63 - cuts.leading_zeros() as usize;
                    consumer.on_mask(pos, cuts);
                    pos += last+1;
                    continue;
                }
            }
            // Unconditional safe-prefix flush (never dropped by Cargo/Linux/Intel builds).
            {
                let stop = (hazard.trailing_zeros() as usize).saturating_sub(3).min(60);
                let tail = if hazard==0 {63} else {stop+2};
                let hi = 63-tail;
                let span = (ws << hi).leading_ones() as usize;
                let keep = stop.min((tail+1).saturating_sub(span+2));
                let cuts = !no_cut & ((1u64<<keep)-1);
                if cuts!=0 {
                    let last=63-cuts.leading_zeros() as usize;
                    consumer.on_mask(pos,cuts);
                    pos+=last+1;
                    continue;
                }
            }
            let target = if hazard != 0 {
                (pos + (hazard.trailing_zeros() as usize) + 1).min(len)
            } else {
                pos + 1
            };
            while pos < target {
                let e = if IS_O200K { scan_one_o200k(s, pos) } else { scan_one_cl100k::<SINGLE_DIGIT>(s, pos) };
                consumer.on_single(e);
                pos = e;
            }
            continue;
        }

        let e = if IS_O200K { scan_one_o200k(s, pos) } else { scan_one_cl100k::<SINGLE_DIGIT>(s, pos) };
        consumer.on_single(e);
        pos = e;
    }
}

#[inline(always)]
pub fn scan_chunk(pattern: PatternKind, s: &[u8], pos: usize, ends: &mut [u32; 256]) -> (usize, usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    unsafe {
        return match pattern {
            PatternKind::Cl100k => scan_chunk_avx512_impl::<false, false>(s, pos, ends),
            PatternKind::O200k => scan_chunk_avx512_impl::<true, false>(s, pos, ends),
            PatternKind::Qwen2 => scan_chunk_avx512_impl::<false, true>(s, pos, ends),
        };
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw"), target_feature = "avx2"))]
    unsafe {
        return match pattern {
            PatternKind::Cl100k => scan_chunk_avx2_impl::<false, false>(s, pos, ends),
            PatternKind::O200k => scan_chunk_avx2_impl::<true, false>(s, pos, ends),
            PatternKind::Qwen2 => scan_chunk_avx2_impl::<false, true>(s, pos, ends),
        };
    }
    #[cfg(not(all(target_arch = "x86_64", any(target_feature = "avx512bw", target_feature = "avx2"))))]
    {
        let len = s.len();
        let mut p = pos;
        let mut n = 0usize;
        match pattern {
            PatternKind::Cl100k => {
                while p < len && n < 256 {
                    let e = scan_one_cl100k::<false>(s, p);
                    ends[n] = e as u32;
                    n += 1;
                    p = e;
                }
            }
            PatternKind::O200k => {
                while p < len && n < 256 {
                    let e = scan_one_o200k(s, p);
                    ends[n] = e as u32;
                    n += 1;
                    p = e;
                }
            }
            PatternKind::Qwen2 => {
                while p < len && n < 256 {
                    let e = scan_one_cl100k::<true>(s, p);
                    ends[n] = e as u32;
                    n += 1;
                    p = e;
                }
            }
        }
        (n, p)
    }
}

pub fn is_single_piece(pattern: PatternKind, s: &[u8]) -> bool {
    !s.is_empty()
        && match pattern {
            PatternKind::Cl100k => scan_one_cl100k::<false>(s, 0) == s.len(),
            PatternKind::O200k => scan_one_o200k(s, 0) == s.len(),
            PatternKind::Qwen2 => scan_one_cl100k::<true>(s, 0) == s.len(),
        }
}
