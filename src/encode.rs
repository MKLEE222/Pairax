// encode.rs: NeonEncode — Stratified O(1) 1-3B exact algebra + compact 4..7B single-u64 SIMD + 8..15B + 16+B
#[cfg(all(not(neon_use_ends), target_arch = "x86_64", not(target_feature = "avx512bw"), target_feature = "avx2"))]
use crate::model::PatternKind;
use crate::model::{
    alt_idx, crc32_u64, NeonModel, NONE_ID, PM3_NONE_ID, S47_EMPTY, S47_ID_MASK,
    S47_SEED1, S47_SEED2, S47_TAG_MASK,
};
use crate::scan::scan_chunk;
#[cfg(all(not(neon_use_ends), target_arch = "x86_64", not(target_feature = "avx512bw"), target_feature = "avx2"))]
use crate::scan::{scan_avx2_with_consumer, BitmapConsumer};
use crate::solve::{
    hash_long, solve_long_general, solve_medium_128, solve_tiny_16, solve_tiny_16_miss,
    solve_tiny_4_7_ascii, solve_tiny_8_15_ascii, NeonScratch, LONG_MASK, MEMO47_MASK, MEMO815_MASK,
};

const LEN_MASK: [u64; 8] = [
    0,
    0x0000_0000_0000_00FF,
    0x0000_0000_0000_FFFF,
    0x0000_0000_00FF_FFFF,
    0x0000_0000_FFFF_FFFF,
    0x0000_00FF_FFFF_FFFF,
    0x0000_FFFF_FFFF_FFFF,
    0x00FF_FFFF_FFFF_FFFF,
];

#[inline(always)]
unsafe fn load_u64_safe(text: &[u8], ps: usize, len: usize) -> u64 {
    if ps + 8 <= text.len() {
        let raw = (text.as_ptr().add(ps) as *const u64).read_unaligned();
        raw & *LEN_MASK.get_unchecked(len)
    } else {
        let mut v = 0u64;
        for j in 0..len {
            v |= (*text.get_unchecked(ps + j) as u64) << (j * 8);
        }
        v
    }
}

#[inline(always)]
unsafe fn load_u128_8_15_safe(text: &[u8], ps: usize, len: usize) -> (u64, u64) {
    let lo = (text.as_ptr().add(ps) as *const u64).read_unaligned();
    let rem = len - 8;
    let hi = if rem == 0 {
        0u64
    } else if ps + 16 <= text.len() {
        let raw = (text.as_ptr().add(ps + 8) as *const u64).read_unaligned();
        raw & *LEN_MASK.get_unchecked(rem)
    } else {
        let mut v = 0u64;
        for j in 0..rem {
            v |= (*text.get_unchecked(ps + 8 + j) as u64) << (j * 8);
        }
        v
    };
    (lo, hi | ((len as u64) << 56))
}

#[inline(always)]
unsafe fn lookup_static47(model: &NeonModel, k59: u64, hi: u64, idx1: usize) -> u32 {
    let tag1 = hi << 20;
    let b1 = model.static47.get_unchecked(idx1);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        let tv = _mm256_set1_epi64x(tag1 as i64);
        let mv = _mm256_set1_epi64x(S47_TAG_MASK as i64);
        let bv = _mm256_load_si256(b1.slots.as_ptr() as *const __m256i);
        let eq_vec = _mm256_cmpeq_epi64(_mm256_and_si256(bv, mv), tv);
        let eq = _mm256_movemask_pd(_mm256_castsi256_pd(eq_vec)) as u32;
        if eq != 0 {
            let hit = _mm256_and_si256(eq_vec, bv);
            let or128 = _mm_or_si128(_mm256_castsi256_si128(hit), _mm256_extracti128_si256::<1>(hit));
            let or64 = _mm_or_si128(or128, _mm_srli_si128::<8>(or128));
            return (_mm_cvtsi128_si32(or64) as u32) & (S47_ID_MASK as u32);
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for w in 0..4 {
            let s = *b1.slots.get_unchecked(w);
            if (s & S47_TAG_MASK) == tag1 {
                return (s & S47_ID_MASK) as u32;
            }
        }
    }
    if *b1.slots.get_unchecked(3) == S47_EMPTY {
        return NONE_ID;
    }
    let hi2 = hi.wrapping_mul(S47_SEED2) ^ (hi >> 19);
    let h2 = crc32_u64(S47_SEED2, hi2) as u32;
    let idx2 = ((k59 as usize) ^ (h2 as usize)) & model.static47_mask;
    let tag2 = tag1 | (1u64 << 19);
    let b2 = model.static47.get_unchecked(idx2);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        let tv = _mm256_set1_epi64x(tag2 as i64);
        let mv = _mm256_set1_epi64x(S47_TAG_MASK as i64);
        let bv = _mm256_load_si256(b2.slots.as_ptr() as *const __m256i);
        let eq_vec = _mm256_cmpeq_epi64(_mm256_and_si256(bv, mv), tv);
        let eq = _mm256_movemask_pd(_mm256_castsi256_pd(eq_vec)) as u32;
        if eq != 0 {
            let hit = _mm256_and_si256(eq_vec, bv);
            let or128 = _mm_or_si128(_mm256_castsi256_si128(hit), _mm256_extracti128_si256::<1>(hit));
            let or64 = _mm_or_si128(or128, _mm_srli_si128::<8>(or128));
            return (_mm_cvtsi128_si32(or64) as u32) & (S47_ID_MASK as u32);
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for w in 0..4 {
            let s = *b2.slots.get_unchecked(w);
            if (s & S47_TAG_MASK) == tag2 {
                return (s & S47_ID_MASK) as u32;
            }
        }
    }
    NONE_ID
}

#[inline(always)]
unsafe fn lookup_static815(model: &NeonModel, lo: u64, hi: u64, h: u32) -> u32 {
    let idx = (h as usize) & model.static815_mask;
    let bkt = model.static815.get_unchecked(idx);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        let vlo = _mm256_set1_epi64x(lo as i64);
        let vhi = _mm256_set1_epi64x(hi as i64);
        let blo = _mm256_load_si256(bkt.k_lo.as_ptr() as *const __m256i);
        let bhi = _mm256_loadu_si256(bkt.k_hi.as_ptr() as *const __m256i);
        let eq = _mm256_and_si256(_mm256_cmpeq_epi64(blo, vlo), _mm256_cmpeq_epi64(bhi, vhi));
        let m = (_mm256_movemask_pd(_mm256_castsi256_pd(eq)) as u32) & 7;
        if m != 0 {
            return *bkt.ids.get_unchecked(m.trailing_zeros() as usize);
        }
        if bkt.overflow == 0 {
            return NONE_ID;
        }
        let idx2 = alt_idx(h, model.static815_mask);
        let bkt2 = model.static815.get_unchecked(idx2);
        let blo2 = _mm256_load_si256(bkt2.k_lo.as_ptr() as *const __m256i);
        let bhi2 = _mm256_loadu_si256(bkt2.k_hi.as_ptr() as *const __m256i);
        let eq2 = _mm256_and_si256(_mm256_cmpeq_epi64(blo2, vlo), _mm256_cmpeq_epi64(bhi2, vhi));
        let m2 = (_mm256_movemask_pd(_mm256_castsi256_pd(eq2)) as u32) & 7;
        if m2 != 0 {
            return *bkt2.ids.get_unchecked(m2.trailing_zeros() as usize);
        }
        if (bkt.overflow & 2) != 0 {
            return model.static815_overflow.get(&(lo, hi)).copied().unwrap_or(NONE_ID);
        }
        return NONE_ID;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for w in 0..3 {
            if *bkt.k_lo.get_unchecked(w) == lo && *bkt.k_hi.get_unchecked(w) == hi {
                return *bkt.ids.get_unchecked(w);
            }
        }
        if bkt.overflow == 0 {
            return NONE_ID;
        }
        let idx2 = alt_idx(h, model.static815_mask);
        let bkt2 = model.static815.get_unchecked(idx2);
        for w in 0..3 {
            if *bkt2.k_lo.get_unchecked(w) == lo && *bkt2.k_hi.get_unchecked(w) == hi {
                return *bkt2.ids.get_unchecked(w);
            }
        }
        if (bkt.overflow & 2) != 0 {
            return model.static815_overflow.get(&(lo, hi)).copied().unwrap_or(NONE_ID);
        }
        NONE_ID
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
enum UnifiedRes {
    Single(u32),
    Dual(u32, u32),
    MissDef,
    MissOvf,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn lookup_unified_1_15<const S47_SHIFT: u32>(model: &NeonModel, lo: u64, hi: u64) -> UnifiedRes {
    use std::arch::x86_64::*;
    let offset = (crc32_u64(0, lo ^ hi) as usize) & (((1usize << (S47_SHIFT + 2)) - 1) << 6);
    let u = &*model.unified.as_ptr().cast::<u8>().add(offset).cast::<crate::model::Unified>();
    let av = _mm256_load_si256((u as *const crate::model::Unified).cast());
    let bv = _mm256_loadu_si256((u as *const crate::model::Unified).cast::<u64>().add(3).cast());
    let eq = _mm256_and_si256(
        _mm256_cmpeq_epi64(av, _mm256_set1_epi64x(lo as i64)),
        _mm256_cmpeq_epi64(bv, _mm256_set1_epi64x(hi as i64)),
    );
    let hits = (_mm256_movemask_pd(_mm256_castsi256_pd(eq)) as u32) & 7;
    if hits != 0 {
        let slot = hits.trailing_zeros() as usize;
        let raw_id = *u.ids.get_unchecked(slot);
        if (raw_id as i32) >= 0 {
            return UnifiedRes::Single(raw_id);
        }
        let id1 = raw_id & 0x3_FFFF;
        let id2 = ((raw_id >> 18) & 0x1FFF) | (((u.full >> (1 + slot * 5)) & 0x1F) << 13);
        return UnifiedRes::Dual(id1, id2);
    }
    if (u.full & 1) == 0 { UnifiedRes::MissDef } else { UnifiedRes::MissOvf }
}

#[inline(always)]
unsafe fn try_emit_closed_pm3_miss(
    model: &NeonModel,
    pp: *const u8,
    sub_s: usize,
    slen: usize,
    out_ptr: *mut u32,
) -> Option<usize> {
    let pm3 = model.premerge3_bmp.as_ptr();
    if slen == 4 {
        let a = *pp.add(sub_s);
        let b0 = *pp.add(sub_s + 1);
        let b1 = *pp.add(sub_s + 2);
        let b2 = *pp.add(sub_s + 3);
        if (0xE0..=0xEF).contains(&b0) && (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
            let cp = (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
            if cp >= 0x0800 && !(0xD800..=0xDFFF).contains(&cp) {
                let pm = *pm3.add(cp as usize);
                let id3 = (pm as u32) & PM3_NONE_ID;
                if id3 != PM3_NONE_ID && (((pm >> 18) as u16) & (1u16 << (a >> 4))) == 0 {
                    *out_ptr = *model.byte2id.as_ptr().add(a as usize);
                    *out_ptr.add(1) = id3;
                    return Some(2);
                }
            }
        }
    } else if slen == 6 {
        let a0 = *pp.add(sub_s);
        let a1 = *pp.add(sub_s + 1);
        let a2 = *pp.add(sub_s + 2);
        let b0 = *pp.add(sub_s + 3);
        let b1 = *pp.add(sub_s + 4);
        let b2 = *pp.add(sub_s + 5);
        if (0xE0..=0xEF).contains(&a0) && (a1 & 0xC0) == 0x80 && (a2 & 0xC0) == 0x80
            && (0xE0..=0xEF).contains(&b0) && (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80
        {
            let cp1 = (((a0 & 0x0F) as u32) << 12) | (((a1 & 0x3F) as u32) << 6) | ((a2 & 0x3F) as u32);
            let cp2 = (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
            if cp1 >= 0x0800 && !(0xD800..=0xDFFF).contains(&cp1)
                && cp2 >= 0x0800 && !(0xD800..=0xDFFF).contains(&cp2)
            {
                let pm1 = *pm3.add(cp1 as usize);
                let id1 = (pm1 as u32) & PM3_NONE_ID;
                let pm2 = *pm3.add(cp2 as usize);
                let id2 = (pm2 as u32) & PM3_NONE_ID;
                if id1 != PM3_NONE_ID && id2 != PM3_NONE_ID
                    && (((pm1 >> 34) as u16) & (1u16 << (b0 & 0xF))) == 0
                    && (((pm2 >> 18) as u16) & (1u16 << (a2 >> 4))) == 0
                {
                    *out_ptr = id1;
                    *out_ptr.add(1) = id2;
                    return Some(2);
                }
            }
        }
    }
    None
}

#[inline(never)]
unsafe fn encode_utf8_3b_seams<const S47_SHIFT: u32>(
    model: &NeonModel,
    piece: &[u8],
    scratch: &mut NeonScratch,
    out: &mut Vec<u32>,
    out_start: *mut u32,
    mut out_ptr: *mut u32,
) -> usize {
    let n = piece.len();
    let pp = piece.as_ptr();
    let b2i = model.byte2id.as_ptr();
    let ex2 = model.exact2.as_ptr();
    let pm3 = model.premerge3_bmp.as_ptr();
    let s47_mask = model.static47_mask;
    let init_ptr = out_ptr;

    // Helper closure-style inline emitter for a closed safe sub-interval [sub_s..sub_e]
    let mut sub_s = 0usize;
    let mut p = 0usize;

    while p < n {
        let b0 = *pp.add(p);
        if (0xE0..=0xEF).contains(&b0) && p + 2 < n {
            let b1 = *pp.add(p + 1);
            let b2 = *pp.add(p + 2);
            if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
                let q = p + 3;
                let is_cut = if q == n {
                    true
                } else if q + 3 <= n {
                    let nb0 = *pp.add(q);
                    let nb1 = *pp.add(q + 1);
                    if (0xE0..=0xEF).contains(&nb0)
                        && (nb1 & 0xC0) == 0x80
                        && (*pp.add(q + 2) & 0xC0) == 0x80
                    {
                        #[cfg(not(neon_no_dual4k))]
                        {
                            match model.check_3b_seam_dual4k(b2, nb0, nb1) {
                                0 => false,
                                1 => true,
                                _ => {
                                    let k6 = if p + 8 <= n {
                                        (pp.add(p) as *const u64).read_unaligned() & 0x0000_FFFF_FFFF_FFFF
                                    } else {
                                        (b0 as u64)
                                            | ((b1 as u64) << 8)
                                            | ((b2 as u64) << 16)
                                            | ((nb0 as u64) << 24)
                                            | ((nb1 as u64) << 32)
                                            | ((*pp.add(q + 2) as u64) << 40)
                                    };
                                    let h = crc32_u64(0x517C_C1B7_2722_0A95, k6) as u32;
                                    let bw = (h as usize) & 8191;
                                    let bm = (1u64 << ((h >> 13) & 63)) | (1u64 << ((h >> 19) & 63));
                                    (*model.seam_bloom_6b.get_unchecked(bw) & bm) != bm
                                }
                            }
                        }
                        #[cfg(neon_no_dual4k)]
                        {
                            let k6 = if p + 8 <= n {
                                (pp.add(p) as *const u64).read_unaligned() & 0x0000_FFFF_FFFF_FFFF
                            } else {
                                (b0 as u64)
                                    | ((b1 as u64) << 8)
                                    | ((b2 as u64) << 16)
                                    | ((nb0 as u64) << 24)
                                    | ((nb1 as u64) << 32)
                                    | ((*pp.add(q + 2) as u64) << 40)
                            };
                            model.is_safe_3b_seam(b2, nb0, nb1, k6)
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };

                p = q;
                if is_cut {
                    let slen = q - sub_s;
                    if slen == 3 {
                        // Reuse already-loaded (b0, b1, b2) directly from registers!
                        let cp = (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
                        let id3 = if cp >= 0x0800 && !(0xD800..=0xDFFF).contains(&cp) {
                            (*pm3.add(cp as usize) as u32) & PM3_NONE_ID
                        } else {
                            PM3_NONE_ID
                        };
                        if id3 != PM3_NONE_ID {
                            *out_ptr = id3;
                            out_ptr = out_ptr.add(1);
                        } else {
                            let p01 = *ex2.add((b0 as usize) | ((b1 as usize) << 8));
                            let p12 = *ex2.add((b1 as usize) | ((b2 as usize) << 8));
                            if p01 == NONE_ID && p12 == NONE_ID {
                                *out_ptr = *b2i.add(b0 as usize);
                                *out_ptr.add(1) = *b2i.add(b1 as usize);
                                *out_ptr.add(2) = *b2i.add(b2 as usize);
                                out_ptr = out_ptr.add(3);
                            } else if p01 <= p12 {
                                *out_ptr = p01 >> 4;
                                *out_ptr.add(1) = *b2i.add(b2 as usize);
                                out_ptr = out_ptr.add(2);
                            } else {
                                *out_ptr = *b2i.add(b0 as usize);
                                *out_ptr.add(1) = p12 >> 4;
                                out_ptr = out_ptr.add(2);
                            }
                        }
                    } else if (4..=7).contains(&slen) {
                        let masked = if sub_s + 8 <= n {
                            let w = (pp.add(sub_s) as *const u64).read_unaligned();
                            #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
                            { core::arch::x86_64::_bzhi_u64(w, (slen as u32) << 3) }
                            #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
                            { w & ((!0u64) >> (64 - (slen << 3))) }
                        } else {
                            load_u64_safe(piece, sub_s, slen)
                        };
                        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                        {
                            match lookup_unified_1_15::<S47_SHIFT>(model, masked, (slen as u64) << 56) {
                                UnifiedRes::Single(sid) => {
                                    *out_ptr = sid;
                                    out_ptr = out_ptr.add(1);
                                }
                                UnifiedRes::Dual(id1, id2) => {
                                    *out_ptr = id1;
                                    *out_ptr.add(1) = id2;
                                    out_ptr = out_ptr.add(2);
                                }
                                UnifiedRes::MissDef => {
                                    if let Some(c) = try_emit_closed_pm3_miss(model, pp, sub_s, slen, out_ptr) {
                                        out_ptr = out_ptr.add(c);
                                    } else {
                                        let c = solve_tiny_16_miss(model, piece.get_unchecked(sub_s..q), out_ptr);
                                        out_ptr = out_ptr.add(c);
                                    }
                                }
                                UnifiedRes::MissOvf => {
                                    let hi = (masked >> S47_SHIFT) | (((slen - 2) as u64) << (56 - S47_SHIFT));
                                    let h1 = crc32_u64(S47_SEED1, hi) as u32;
                                    let idx1 = ((masked as usize) ^ (h1 as usize)) & s47_mask;
                                    let sid = lookup_static47(model, masked, hi, idx1);
                                    if sid != NONE_ID {
                                        *out_ptr = sid;
                                        out_ptr = out_ptr.add(1);
                                    } else if let Some(c) = try_emit_closed_pm3_miss(model, pp, sub_s, slen, out_ptr) {
                                        out_ptr = out_ptr.add(c);
                                    } else {
                                        let c = solve_tiny_16_miss(model, piece.get_unchecked(sub_s..q), out_ptr);
                                        out_ptr = out_ptr.add(c);
                                    }
                                }
                            }
                        }
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                        {
                            let hi = (masked >> S47_SHIFT) | (((slen - 2) as u64) << (56 - S47_SHIFT));
                            let h1 = crc32_u64(S47_SEED1, hi) as u32;
                            let idx1 = ((masked as usize) ^ (h1 as usize)) & s47_mask;
                            let sid = lookup_static47(model, masked, hi, idx1);
                            if sid != NONE_ID {
                                *out_ptr = sid;
                                out_ptr = out_ptr.add(1);
                            } else {
                                let c = solve_tiny_16_miss(model, piece.get_unchecked(sub_s..q), out_ptr);
                                out_ptr = out_ptr.add(c);
                            }
                        }
                    } else if slen <= 15 {
                        if slen >= 8 {
                            let (lo, hi) = load_u128_8_15_safe(piece, sub_s, slen);
                            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                            {
                                match lookup_unified_1_15::<S47_SHIFT>(model, lo, hi) {
                                    UnifiedRes::Single(sid) => {
                                        *out_ptr = sid;
                                        out_ptr = out_ptr.add(1);
                                    }
                                    UnifiedRes::Dual(id1, id2) => {
                                        *out_ptr = id1;
                                        *out_ptr.add(1) = id2;
                                        out_ptr = out_ptr.add(2);
                                    }
                                    UnifiedRes::MissDef => {
                                        let c = if ((lo | (hi & 0x00FF_FFFF_FFFF_FFFF)) & 0x8080_8080_8080_8080) == 0 {
                                            solve_tiny_8_15_ascii(model, lo, hi, slen, out_ptr)
                                        } else {
                                            solve_tiny_16_miss(model, piece.get_unchecked(sub_s..q), out_ptr)
                                        };
                                        out_ptr = out_ptr.add(c);
                                    }
                                    UnifiedRes::MissOvf => {
                                        let h = crc32_u64(crc32_u64(0, lo), hi) as u32;
                                        let sid = lookup_static815(model, lo, hi, h);
                                        if sid != NONE_ID {
                                            *out_ptr = sid;
                                            out_ptr = out_ptr.add(1);
                                        } else if ((lo | (hi & 0x00FF_FFFF_FFFF_FFFF)) & 0x8080_8080_8080_8080) == 0 {
                                            let c = solve_tiny_8_15_ascii(model, lo, hi, slen, out_ptr);
                                            out_ptr = out_ptr.add(c);
                                        } else {
                                            let c = solve_tiny_16_miss(model, piece.get_unchecked(sub_s..q), out_ptr);
                                            out_ptr = out_ptr.add(c);
                                        }
                                    }
                                }
                            }
                            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                            {
                                let h = crc32_u64(crc32_u64(0, lo), hi) as u32;
                                let sid = lookup_static815(model, lo, hi, h);
                                if sid != NONE_ID {
                                    *out_ptr = sid;
                                    out_ptr = out_ptr.add(1);
                                } else if ((lo | (hi & 0x00FF_FFFF_FFFF_FFFF)) & 0x8080_8080_8080_8080) == 0 {
                                    let c = solve_tiny_8_15_ascii(model, lo, hi, slen, out_ptr);
                                    out_ptr = out_ptr.add(c);
                                } else {
                                    let c = solve_tiny_16_miss(model, piece.get_unchecked(sub_s..q), out_ptr);
                                    out_ptr = out_ptr.add(c);
                                }
                            }
                        } else {
                            let c = solve_tiny_16(model, piece.get_unchecked(sub_s..q), out_ptr);
                            out_ptr = out_ptr.add(c);
                        }
                    } else if slen <= 256 {
                        if let Some(c) = solve_medium_128(model, piece.get_unchecked(sub_s..q), out_ptr) {
                            out_ptr = out_ptr.add(c);
                        } else {
                            let cur_len = out_ptr.offset_from(out_start) as usize;
                            out.set_len(cur_len);
                            let c = solve_long_general(model, piece.get_unchecked(sub_s..q), scratch, out);
                            out_ptr = out.as_mut_ptr().add(cur_len + c);
                        }
                    } else {
                        let cur_len = out_ptr.offset_from(out_start) as usize;
                        out.set_len(cur_len);
                        let c = solve_long_general(model, piece.get_unchecked(sub_s..q), scratch, out);
                        out_ptr = out.as_mut_ptr().add(cur_len + c);
                    }
                    sub_s = q;
                }
                continue;
            }
        }
        p += 1;
    }

    if sub_s < n {
        let rem = piece.get_unchecked(sub_s..n);
        let slen = rem.len();
        if slen <= 16 {
            let c = solve_tiny_16(model, rem, out_ptr);
            out_ptr = out_ptr.add(c);
        } else if slen <= 256 {
            if let Some(c) = solve_medium_128(model, rem, out_ptr) {
                out_ptr = out_ptr.add(c);
            } else {
                let cur_len = out_ptr.offset_from(out_start) as usize;
                out.set_len(cur_len);
                let c = solve_long_general(model, rem, scratch, out);
                out_ptr = out.as_mut_ptr().add(cur_len + c);
            }
        } else {
            let cur_len = out_ptr.offset_from(out_start) as usize;
            out.set_len(cur_len);
            let c = solve_long_general(model, rem, scratch, out);
            out_ptr = out.as_mut_ptr().add(cur_len + c);
        }
    }
    out_ptr.offset_from(init_ptr) as usize
}

/// Lean 3-arg 3B UTF-8 safe-seam decomposer for `len = 8..=15` static+memo815 misses:
/// never touches `scratch`, `out`, or `out_start`, avoiding register spills in `encode_into_impl`.
#[allow(dead_code)]
#[inline(never)]
unsafe fn encode_utf8_3b_seams_short<const S47_SHIFT: u32>(
    model: &NeonModel,
    piece: &[u8],
    mut out_ptr: *mut u32,
) -> usize {
    let n = piece.len();
    let pp = piece.as_ptr();
    let b2i = model.byte2id.as_ptr();
    let ex2 = model.exact2.as_ptr();
    let pm3 = model.premerge3_bmp.as_ptr();
    let s47_mask = model.static47_mask;
    let init_ptr = out_ptr;
    let mut sub_s = 0usize;
    let mut p = 0usize;

    while p < n {
        let b0 = *pp.add(p);
        if (0xE0..=0xEF).contains(&b0)
            && p + 2 < n
            && (*pp.add(p + 1) & 0xC0) == 0x80
            && (*pp.add(p + 2) & 0xC0) == 0x80
        {
            let q = p + 3;
            let is_cut = if q == n {
                true
            } else if q + 3 <= n {
                let nb0 = *pp.add(q);
                let nb1 = *pp.add(q + 1);
                if (0xE0..=0xEF).contains(&nb0)
                    && (nb1 & 0xC0) == 0x80
                    && (*pp.add(q + 2) & 0xC0) == 0x80
                {
                    #[cfg(not(neon_no_dual4k))]
                    {
                        match model.check_3b_seam_dual4k(*pp.add(q - 1), nb0, nb1) {
                            0 => false,
                            1 => true,
                            _ => {
                                let k6 = if p + 8 <= n {
                                    (pp.add(p) as *const u64).read_unaligned() & 0x0000_FFFF_FFFF_FFFF
                                } else {
                                    let mut v = 0u64;
                                    for j in 0..6 {
                                        v |= (*pp.add(p + j) as u64) << (j * 8);
                                    }
                                    v
                                };
                                let h = crc32_u64(0x517C_C1B7_2722_0A95, k6) as u32;
                                let bw = (h as usize) & 8191;
                                let bm = (1u64 << ((h >> 13) & 63)) | (1u64 << ((h >> 19) & 63));
                                (*model.seam_bloom_6b.get_unchecked(bw) & bm) != bm
                            }
                        }
                    }
                    #[cfg(neon_no_dual4k)]
                    {
                        let k6 = if p + 8 <= n {
                            (pp.add(p) as *const u64).read_unaligned() & 0x0000_FFFF_FFFF_FFFF
                        } else {
                            let mut v = 0u64;
                            for j in 0..6 {
                                v |= (*pp.add(p + j) as u64) << (j * 8);
                            }
                            v
                        };
                        model.is_safe_3b_seam(*pp.add(q - 1), nb0, nb1, k6)
                    }
                } else {
                    false
                }
            } else {
                false
            };

            p = q;
            if is_cut {
                let slen = q - sub_s;
                if slen == 3 {
                    let c0 = *pp.add(sub_s);
                    let c1 = *pp.add(sub_s + 1);
                    let c2 = *pp.add(sub_s + 2);
                    let cp = (((c0 & 0x0F) as u32) << 12) | (((c1 & 0x3F) as u32) << 6) | ((c2 & 0x3F) as u32);
                    let id3 = if cp >= 0x0800 && !(0xD800..=0xDFFF).contains(&cp) {
                        (*pm3.add(cp as usize) as u32) & PM3_NONE_ID
                    } else {
                        PM3_NONE_ID
                    };
                    if id3 != PM3_NONE_ID {
                        *out_ptr = id3;
                        out_ptr = out_ptr.add(1);
                    } else {
                        let p01 = *ex2.add((c0 as usize) | ((c1 as usize) << 8));
                        let p12 = *ex2.add((c1 as usize) | ((c2 as usize) << 8));
                        if p01 == NONE_ID && p12 == NONE_ID {
                            *out_ptr = *b2i.add(c0 as usize);
                            *out_ptr.add(1) = *b2i.add(c1 as usize);
                            *out_ptr.add(2) = *b2i.add(c2 as usize);
                            out_ptr = out_ptr.add(3);
                        } else if p01 <= p12 {
                            *out_ptr = p01 >> 4;
                            *out_ptr.add(1) = *b2i.add(c2 as usize);
                            out_ptr = out_ptr.add(2);
                        } else {
                            *out_ptr = *b2i.add(c0 as usize);
                            *out_ptr.add(1) = p12 >> 4;
                            out_ptr = out_ptr.add(2);
                        }
                    }
                } else if (4..=7).contains(&slen) {
                    let masked = if sub_s + 8 <= n {
                        let w = (pp.add(sub_s) as *const u64).read_unaligned();
                        #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
                        { core::arch::x86_64::_bzhi_u64(w, (slen as u32) << 3) }
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
                        { w & ((!0u64) >> (64 - (slen << 3))) }
                    } else {
                        load_u64_safe(piece, sub_s, slen)
                    };
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                    {
                        match lookup_unified_1_15::<S47_SHIFT>(model, masked, (slen as u64) << 56) {
                            UnifiedRes::Single(sid) => {
                                *out_ptr = sid;
                                out_ptr = out_ptr.add(1);
                            }
                            UnifiedRes::Dual(id1, id2) => {
                                *out_ptr = id1;
                                *out_ptr.add(1) = id2;
                                out_ptr = out_ptr.add(2);
                            }
                            UnifiedRes::MissDef => {
                                if let Some(c) = try_emit_closed_pm3_miss(model, pp, sub_s, slen, out_ptr) {
                                    out_ptr = out_ptr.add(c);
                                } else {
                                    let c = solve_tiny_16_miss(model, piece.get_unchecked(sub_s..q), out_ptr);
                                    out_ptr = out_ptr.add(c);
                                }
                            }
                            UnifiedRes::MissOvf => {
                                let hi = (masked >> S47_SHIFT) | (((slen - 2) as u64) << (56 - S47_SHIFT));
                                let h1 = crc32_u64(S47_SEED1, hi) as u32;
                                let idx1 = ((masked as usize) ^ (h1 as usize)) & s47_mask;
                                let sid = lookup_static47(model, masked, hi, idx1);
                                if sid != NONE_ID {
                                    *out_ptr = sid;
                                    out_ptr = out_ptr.add(1);
                                } else if let Some(c) = try_emit_closed_pm3_miss(model, pp, sub_s, slen, out_ptr) {
                                    out_ptr = out_ptr.add(c);
                                } else {
                                    let c = solve_tiny_16_miss(model, piece.get_unchecked(sub_s..q), out_ptr);
                                    out_ptr = out_ptr.add(c);
                                }
                            }
                        }
                    }
                    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                    {
                        let hi = (masked >> S47_SHIFT) | (((slen - 2) as u64) << (56 - S47_SHIFT));
                        let h1 = crc32_u64(S47_SEED1, hi) as u32;
                        let idx1 = ((masked as usize) ^ (h1 as usize)) & s47_mask;
                        let sid = lookup_static47(model, masked, hi, idx1);
                        if sid != NONE_ID {
                            *out_ptr = sid;
                            out_ptr = out_ptr.add(1);
                        } else {
                            let c = solve_tiny_16(model, piece.get_unchecked(sub_s..q), out_ptr);
                            out_ptr = out_ptr.add(c);
                        }
                    }
                } else {
                    let c = solve_tiny_16(model, piece.get_unchecked(sub_s..q), out_ptr);
                    out_ptr = out_ptr.add(c);
                }
                sub_s = q;
            }
        } else {
            p += 1;
        }
    }

    if sub_s < n {
        let c = solve_tiny_16(model, piece.get_unchecked(sub_s..n), out_ptr);
        out_ptr = out_ptr.add(c);
    }
    out_ptr.offset_from(init_ptr) as usize
}

/// Vocab-driven 2B-to-2B UTF-8 safe-seam decomposer (enabled only when `SEAM2B == true`,
/// i.e., fixed vocab has dense 2B seams like `cl100k_base`; 0 runtime cost on sparse vocabs).
#[allow(dead_code)]
#[inline(never)]
unsafe fn encode_utf8_2b_seams<const S47_SHIFT: u32>(
    model: &NeonModel,
    piece: &[u8],
    scratch: &mut NeonScratch,
    out: &mut Vec<u32>,
    out_start: *mut u32,
    mut out_ptr: *mut u32,
) -> usize {
    let n = piece.len();
    let pp = piece.as_ptr();
    let b2i = model.byte2id.as_ptr();
    let ex2 = model.exact2.as_ptr();
    let s47_mask = model.static47_mask;
    let init_ptr = out_ptr;
    let mut sub_s = 0usize;
    let mut p = 0usize;

    while p < n {
        let b0 = *pp.add(p);
        if (0xC2..=0xDF).contains(&b0) && p + 1 < n && (*pp.add(p + 1) & 0xC0) == 0x80 {
            let q = p + 2;
            let is_cut = if q == n {
                true
            } else if q + 2 <= n {
                let nb0 = *pp.add(q);
                if (0xC2..=0xDF).contains(&nb0) && (*pp.add(q + 1) & 0xC0) == 0x80 {
                    let k4 = (pp.add(p) as *const u32).read_unaligned();
                    model.is_safe_2b_seam(*pp.add(q - 1), nb0, k4)
                } else {
                    false
                }
            } else {
                false
            };

            p = q;
            if is_cut {
                let slen = q - sub_s;
                if slen == 2 {
                    let c0 = *pp.add(sub_s) as usize;
                    let c1 = *pp.add(sub_s + 1) as usize;
                    let raw = *ex2.add(c0 | (c1 << 8));
                    if raw != NONE_ID {
                        #[cfg(not(neon_no_cert4))]
                        { *out_ptr = raw >> 4; }
                        #[cfg(neon_no_cert4)]
                        { *out_ptr = raw >> 2; }
                        out_ptr = out_ptr.add(1);
                    } else {
                        *out_ptr = *b2i.add(c0);
                        *out_ptr.add(1) = *b2i.add(c1);
                        out_ptr = out_ptr.add(2);
                    }
                } else if (4..=7).contains(&slen) {
                    let masked = if sub_s + 8 <= n {
                        let w = (pp.add(sub_s) as *const u64).read_unaligned();
                        #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
                        { core::arch::x86_64::_bzhi_u64(w, (slen as u32) << 3) }
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
                        { w & ((!0u64) >> (64 - (slen << 3))) }
                    } else {
                        load_u64_safe(piece, sub_s, slen)
                    };
                    let hi = (masked >> S47_SHIFT) | (((slen - 2) as u64) << (56 - S47_SHIFT));
                    let h1 = crc32_u64(S47_SEED1, hi) as u32;
                    let idx1 = ((masked as usize) ^ (h1 as usize)) & s47_mask;
                    let sid = lookup_static47(model, masked, hi, idx1);
                    if sid != NONE_ID {
                        *out_ptr = sid;
                        out_ptr = out_ptr.add(1);
                    } else {
                        let c = solve_tiny_16(model, piece.get_unchecked(sub_s..q), out_ptr);
                        out_ptr = out_ptr.add(c);
                    }
                } else if slen <= 16 {
                    let c = solve_tiny_16(model, piece.get_unchecked(sub_s..q), out_ptr);
                    out_ptr = out_ptr.add(c);
                } else if slen <= 256 {
                    if let Some(c) = solve_medium_128(model, piece.get_unchecked(sub_s..q), out_ptr) {
                        out_ptr = out_ptr.add(c);
                    } else {
                        let cur_len = out_ptr.offset_from(out_start) as usize;
                        out.set_len(cur_len);
                        let c = solve_long_general(model, piece.get_unchecked(sub_s..q), scratch, out);
                        out_ptr = out.as_mut_ptr().add(cur_len + c);
                    }
                } else {
                    let cur_len = out_ptr.offset_from(out_start) as usize;
                    out.set_len(cur_len);
                    let c = solve_long_general(model, piece.get_unchecked(sub_s..q), scratch, out);
                    out_ptr = out.as_mut_ptr().add(cur_len + c);
                }
                sub_s = q;
            }
        } else {
            p += 1;
        }
    }

    if sub_s < n {
        let rem = piece.get_unchecked(sub_s..n);
        let slen = rem.len();
        if slen <= 16 {
            let c = solve_tiny_16(model, rem, out_ptr);
            out_ptr = out_ptr.add(c);
        } else if slen <= 256 {
            if let Some(c) = solve_medium_128(model, rem, out_ptr) {
                out_ptr = out_ptr.add(c);
            } else {
                let cur_len = out_ptr.offset_from(out_start) as usize;
                out.set_len(cur_len);
                let c = solve_long_general(model, rem, scratch, out);
                out_ptr = out.as_mut_ptr().add(cur_len + c);
            }
        } else {
            let cur_len = out_ptr.offset_from(out_start) as usize;
            out.set_len(cur_len);
            let c = solve_long_general(model, rem, scratch, out);
            out_ptr = out.as_mut_ptr().add(cur_len + c);
        }
    }
    out_ptr.offset_from(init_ptr) as usize
}

/// Lean 3-arg vocab-driven 2B-to-2B UTF-8 safe-seam decomposer for `len = 8..=15`
/// (enabled ONLY when `SEAM2B == true`, e.g., `cl100k_base` 66.9% safe seams on Arabic; 0 cost on `o200k_base`).
#[allow(dead_code)]
#[inline(never)]
unsafe fn encode_utf8_2b_seams_short<const S47_SHIFT: u32>(
    model: &NeonModel,
    piece: &[u8],
    mut out_ptr: *mut u32,
) -> usize {
    let n = piece.len();
    let pp = piece.as_ptr();
    let b2i = model.byte2id.as_ptr();
    let ex2 = model.exact2.as_ptr();
    let s47_mask = model.static47_mask;
    let init_ptr = out_ptr;
    let mut sub_s = 0usize;
    let mut p = 0usize;

    while p < n {
        let b0 = *pp.add(p);
        if (0xC2..=0xDF).contains(&b0) && p + 1 < n {
            let b1 = *pp.add(p + 1);
            if (b1 & 0xC0) == 0x80 {
                let q = p + 2;
                let is_cut = if q == n {
                    true
                } else if q + 2 <= n {
                    let nb0 = *pp.add(q);
                    if (0xC2..=0xDF).contains(&nb0) && (*pp.add(q + 1) & 0xC0) == 0x80 {
                        let k4 = (pp.add(p) as *const u32).read_unaligned();
                        model.is_safe_2b_seam(b1, nb0, k4)
                    } else {
                        false
                    }
                } else {
                    false
                };

                p = q;
                if is_cut {
                    let slen = q - sub_s;
                    if slen == 2 {
                        let raw = *ex2.add((b0 as usize) | ((b1 as usize) << 8));
                        if raw != NONE_ID {
                            #[cfg(not(neon_no_cert4))]
                            { *out_ptr = raw >> 4; }
                            #[cfg(neon_no_cert4)]
                            { *out_ptr = raw >> 2; }
                            out_ptr = out_ptr.add(1);
                        } else {
                            *out_ptr = *b2i.add(b0 as usize);
                            *out_ptr.add(1) = *b2i.add(b1 as usize);
                            out_ptr = out_ptr.add(2);
                        }
                    } else if (4..=7).contains(&slen) {
                        let masked = if sub_s + 8 <= n {
                            let w = (pp.add(sub_s) as *const u64).read_unaligned();
                            #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
                            { core::arch::x86_64::_bzhi_u64(w, (slen as u32) << 3) }
                            #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
                            { w & ((!0u64) >> (64 - (slen << 3))) }
                        } else {
                            load_u64_safe(piece, sub_s, slen)
                        };
                        let hi = (masked >> S47_SHIFT) | (((slen - 2) as u64) << (56 - S47_SHIFT));
                        let h1 = crc32_u64(S47_SEED1, hi) as u32;
                        let idx1 = ((masked as usize) ^ (h1 as usize)) & s47_mask;
                        let sid = lookup_static47(model, masked, hi, idx1);
                        if sid != NONE_ID {
                            *out_ptr = sid;
                            out_ptr = out_ptr.add(1);
                        } else {
                            let c = solve_tiny_16(model, piece.get_unchecked(sub_s..q), out_ptr);
                            out_ptr = out_ptr.add(c);
                        }
                    } else {
                        let c = solve_tiny_16(model, piece.get_unchecked(sub_s..q), out_ptr);
                        out_ptr = out_ptr.add(c);
                    }
                    sub_s = q;
                }
                continue;
            }
        }
        p += 1;
    }

    if sub_s < n {
        let c = solve_tiny_16(model, piece.get_unchecked(sub_s..n), out_ptr);
        out_ptr = out_ptr.add(c);
    }
    out_ptr.offset_from(init_ptr) as usize
}

/// Cold out-of-line handler for 2..=7B primary-bucket static47 misses:
/// checks cuckoo-alt bucket, exact 2B/3B closed form, memo47 hit, and 4..=7B solve + memo insert.
/// Inlined into `handle_miss_2_7` (which is `#[inline(never)]`) to eliminate double-call overhead!
#[allow(dead_code)]
#[inline(always)]
unsafe fn encode_miss_2_7_cold(
    model: &NeonModel,
    text: &[u8],
    ps: usize,
    len: usize,
    masked: u64,
    hi: u64,
    idx1: usize,
    epoch_tag: u32,
    scratch: &mut NeonScratch,
    out_ptr: *mut u32,
) -> *mut u32 {
    let b1 = model.static47.get_unchecked(idx1);
    if *b1.slots.get_unchecked(3) != S47_EMPTY {
        let hi2 = hi.wrapping_mul(S47_SEED2) ^ (hi >> 19);
        let h2 = crc32_u64(S47_SEED2, hi2) as u32;
        let idx2 = ((masked as usize) ^ (h2 as usize)) & model.static47_mask;
        let tag2 = (hi << 20) | (1u64 << 19);
        let b2 = model.static47.get_unchecked(idx2);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            let tv = _mm256_set1_epi64x(tag2 as i64);
            let mv = _mm256_set1_epi64x(S47_TAG_MASK as i64);
            let bv = _mm256_load_si256(b2.slots.as_ptr() as *const __m256i);
            let eq = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(bv, mv), tv))) as u32;
            if eq != 0 {
                *out_ptr = (*b2.slots.get_unchecked(eq.trailing_zeros() as usize) & S47_ID_MASK) as u32;
                return out_ptr.add(1);
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            for w in 0..4 {
                let sv = *b2.slots.get_unchecked(w);
                if (sv & S47_TAG_MASK) == tag2 {
                    *out_ptr = (sv & S47_ID_MASK) as u32;
                    return out_ptr.add(1);
                }
            }
        }
    }
    let b2i = model.byte2id.as_ptr();
    if len == 2 {
        *out_ptr = *b2i.add((masked & 0xFF) as usize);
        *out_ptr.add(1) = *b2i.add(((masked >> 8) & 0xFF) as usize);
        return out_ptr.add(2);
    }
    if len == 3 {
        let ex2 = model.exact2.as_ptr();
        let b0 = (masked & 0xFF) as usize;
        let b1b = ((masked >> 8) & 0xFF) as usize;
        let b2b = ((masked >> 16) & 0xFF) as usize;
        let p01 = *ex2.add(b0 | (b1b << 8));
        let p12 = *ex2.add(b1b | (b2b << 8));
        if p01 == NONE_ID && p12 == NONE_ID {
            *out_ptr = *b2i.add(b0);
            *out_ptr.add(1) = *b2i.add(b1b);
            *out_ptr.add(2) = *b2i.add(b2b);
            return out_ptr.add(3);
        } else if p01 <= p12 {
            #[cfg(not(neon_no_cert4))]
            { *out_ptr = p01 >> 4; }
            #[cfg(neon_no_cert4)]
            { *out_ptr = p01 >> 2; }
            *out_ptr.add(1) = *b2i.add(b2b);
            return out_ptr.add(2);
        } else {
            *out_ptr = *b2i.add(b0);
            #[cfg(not(neon_no_cert4))]
            { *out_ptr.add(1) = p12 >> 4; }
            #[cfg(neon_no_cert4)]
            { *out_ptr.add(1) = p12 >> 2; }
            return out_ptr.add(2);
        }
    }
    let k59 = masked | (((len - 2) as u64) << 56);
    let mb = scratch.memo47.get_unchecked_mut(idx1 & MEMO47_MASK);
    for w in 0..2 {
        if mb.keys[w] == k59 && (mb.meta[w] & !0xFu32) == epoch_tag {
            let cnt = (mb.meta[w] & 0xF) as usize;
            if cnt <= 4 {
                std::ptr::copy_nonoverlapping(mb.ids[w].as_ptr(), out_ptr, 4);
                return out_ptr.add(cnt);
            } else {
                let aoff = mb.ids[w][0] as usize;
                let acnt = mb.ids[w][1] as usize;
                std::ptr::copy_nonoverlapping(scratch.arena_ids.as_ptr().add(aoff), out_ptr, acnt);
                return out_ptr.add(acnt);
            }
        }
    }
    let cnt = if (k59 & 0x0080_8080_8080_8080) == 0 {
        solve_tiny_4_7_ascii(model, k59, len, out_ptr)
    } else {
        solve_tiny_16_miss(model, text.get_unchecked(ps..ps + len), out_ptr)
    };
    let vic = if (mb.meta[0] & !0xFu32) != epoch_tag {
        0usize
    } else if (mb.meta[1] & !0xFu32) != epoch_tag {
        1usize
    } else {
        let v = (mb.victim & 1) as usize;
        mb.victim = mb.victim.wrapping_add(1);
        v
    };
    if cnt <= 4 {
        mb.keys[vic] = k59;
        mb.meta[vic] = epoch_tag | (cnt as u32);
        for j in 0..cnt {
            mb.ids[vic][j] = *out_ptr.add(j);
        }
    } else {
        let sl = std::slice::from_raw_parts(out_ptr, cnt);
        if let Some(aoff) = scratch.arena_push_ids(sl) {
            let mb2 = scratch.memo47.get_unchecked_mut(idx1 & MEMO47_MASK);
            mb2.keys[vic] = k59;
            mb2.meta[vic] = epoch_tag | 15;
            mb2.ids[vic][0] = aoff;
            mb2.ids[vic][1] = cnt as u32;
        }
    }
    out_ptr.add(cnt)
}

/// Out-of-line handler for pieces with len >= 8 (static815 + memo815 + long + 3B seams).
/// Inlined into `handle_ge8` (which is `#[inline(never)]`) to eliminate double-call overhead!
#[allow(dead_code)]
#[inline(always)]
unsafe fn encode_piece_ge8_cold<const S47_SHIFT: u32,const LONG:bool>(
    model: &NeonModel,
    text: &[u8],
    ps: usize,
    e: usize,
    safe16: bool,
    epoch_tag: u32,
    scratch: &mut NeonScratch,
    out: &mut Vec<u32>,
    out_start: *mut u32,
    mut out_ptr: *mut u32,
) -> *mut u32 {
    let len = e - ps;
    let tptr = text.as_ptr();
    if !LONG && len <= 15 {
        let (lo, hi) = if safe16 {
            let lo = (tptr.add(ps) as *const u64).read_unaligned();
            let rem = len - 8;
            let hi_raw = (tptr.add(ps + 8) as *const u64).read_unaligned() & *LEN_MASK.get_unchecked(rem);
            (lo, hi_raw | ((len as u64) << 56))
        } else {
            load_u128_8_15_safe(text, ps, len)
        };
        if lo == 0x2020_2020_2020_2020u64
            && (hi & 0x00FF_FFFF_FFFF_FFFF) == (0x2020_2020_2020_2020u64 & *LEN_MASK.get_unchecked(len - 8))
        {
            let (off, cnt) = *model.space_run_meta.get_unchecked(len);
            std::ptr::copy_nonoverlapping(model.space_run_ids.as_ptr().add(off as usize), out_ptr, cnt as usize);
            return out_ptr.add(cnt as usize);
        }
        let h = crc32_u64(crc32_u64(0, lo), hi) as u32;
        let id = lookup_static815(model, lo, hi, h);
        if id != NONE_ID {
            *out_ptr = id;
            return out_ptr.add(1);
        }
        let mb = scratch.memo815.get_unchecked_mut((h as usize) & MEMO815_MASK);
        for w in 0..2 {
            let sl = mb.slots.get_unchecked(w);
            if sl.k_lo == lo && sl.k_hi == hi && (sl.meta & !0xFu32) == epoch_tag {
                let cnt = (sl.meta & 0xF) as usize;
                if cnt <= 4 {
                    std::ptr::copy_nonoverlapping(sl.ids.as_ptr(), out_ptr, 4);
                    return out_ptr.add(cnt);
                } else if cnt <= 8 {
                    std::ptr::copy_nonoverlapping(sl.ids.as_ptr(), out_ptr, 8);
                    return out_ptr.add(cnt);
                } else if cnt <= 10 {
                    std::ptr::copy_nonoverlapping(sl.ids.as_ptr(), out_ptr, cnt);
                    return out_ptr.add(cnt);
                } else {
                    let aoff = sl.ids[0] as usize;
                    let acnt = sl.ids[1] as usize;
                    std::ptr::copy_nonoverlapping(scratch.arena_ids.as_ptr().add(aoff), out_ptr, acnt);
                    return out_ptr.add(acnt);
                }
            }
        }
        let hi_bytes = hi & 0x00FF_FFFF_FFFF_FFFF;
        let cnt = if ((lo | hi_bytes) & 0x8080_8080_8080_8080) == 0 {
            solve_tiny_8_15_ascii(model, lo, hi, len, out_ptr)
        } else {
            let b0 = lo as u8;
            let b1 = (lo >> 8) as u8;
            if (0xE0..=0xEF).contains(&b0) || (0xE0..=0xEF).contains(&b1) {
                encode_utf8_3b_seams_short::<S47_SHIFT>(model, text.get_unchecked(ps..e), out_ptr)
            } else {
                solve_tiny_16_miss(model, text.get_unchecked(ps..e), out_ptr)
            }
        };
        let mb = scratch.memo815.get_unchecked_mut((h as usize) & MEMO815_MASK);
        let vic = if (mb.slots[0].meta & !0xFu32) != epoch_tag {
            0usize
        } else if (mb.slots[1].meta & !0xFu32) != epoch_tag {
            1usize
        } else {
            let v = (mb.slots[0].victim & 1) as usize;
            mb.slots[0].victim = mb.slots[0].victim.wrapping_add(1);
            v
        };
        if cnt <= 10 {
            let dst = mb.slots.get_unchecked_mut(vic);
            dst.k_lo = lo;
            dst.k_hi = hi;
            dst.meta = epoch_tag | (cnt as u32);
            std::ptr::copy_nonoverlapping(out_ptr, dst.ids.as_mut_ptr(), cnt);
        } else {
            let sl = std::slice::from_raw_parts(out_ptr, cnt);
            if let Some(aoff) = scratch.arena_push_ids(sl) {
                let mb2 = scratch.memo815.get_unchecked_mut((h as usize) & MEMO815_MASK);
                let dst = mb2.slots.get_unchecked_mut(vic);
                dst.k_lo = lo;
                dst.k_hi = hi;
                dst.meta = epoch_tag | 15;
                dst.ids[0] = aoff;
                dst.ids[1] = cnt as u32;
            }
        }
        return out_ptr.add(cnt);
    }

    let piece = text.get_unchecked(ps..e);
    if len <= 256 && *tptr.add(ps) == b' ' && piece.iter().all(|&b| b == b' ') {
        let (off, cnt) = *model.space_run_meta.get_unchecked(len);
        std::ptr::copy_nonoverlapping(model.space_run_ids.as_ptr().add(off as usize), out_ptr, cnt as usize);
        return out_ptr.add(cnt as usize);
    }
    let h = hash_long(piece);
    let sid = model.lookup_static16p(piece, h);
    if sid != NONE_ID {
        *out_ptr = sid;
        return out_ptr.add(1);
    }
    let lb = scratch.long_tbl.get_unchecked((h as usize) & LONG_MASK);
    for w in 0..2 {
        let ls = lb.slots.get_unchecked(w);
        if ls.epoch == scratch.epoch && ls.hash == h && ls.len as usize == len {
            let boff = ls.byte_off as usize;
            if scratch.arena_bytes.get_unchecked(boff..boff + len) == piece {
                let ioff = ls.id_off as usize;
                let hit_cnt = ls.n_ids as usize;
                std::ptr::copy_nonoverlapping(scratch.arena_ids.as_ptr().add(ioff), out_ptr, hit_cnt);
                return out_ptr.add(hit_cnt);
            }
        }
    }
    let b0 = *tptr.add(ps);
    let b1 = *tptr.add(ps + 1);
    let cnt = if (0xE0..=0xEF).contains(&b0) || (0xE0..=0xEF).contains(&b1) {
        let cur_off = out_ptr.offset_from(out_start) as usize;
        let c = encode_utf8_3b_seams::<S47_SHIFT>(model, piece, scratch, out, out_start, out_ptr);
        out_ptr = out.as_mut_ptr().add(cur_off);
        c
    } else if len == 16 {
        solve_tiny_16_miss(model, piece, out_ptr)
    } else if len <= 256 {
        if let Some(c) = solve_medium_128(model, piece, out_ptr) {
            c
        } else {
            let cur_len = out_ptr.offset_from(out_start) as usize;
            out.set_len(cur_len);
            let c = solve_long_general(model, piece, scratch, out);
            out_ptr = out.as_mut_ptr().add(cur_len);
            c
        }
    } else {
        let cur_len = out_ptr.offset_from(out_start) as usize;
        out.set_len(cur_len);
        let c = solve_long_general(model, piece, scratch, out);
        out_ptr = out.as_mut_ptr().add(cur_len);
        c
    };
    let sl = std::slice::from_raw_parts(out_ptr, cnt);
    if let Some((boff, ioff)) = scratch.arena_push_long(piece, sl) {
        let lbm = scratch.long_tbl.get_unchecked_mut((h as usize) & LONG_MASK);
        let vic = (lbm.victim & 1) as usize;
        lbm.victim = lbm.victim.wrapping_add(1);
        let ls = lbm.slots.get_unchecked_mut(vic);
        ls.hash = h;
        ls.len = len as u32;
        ls.epoch = scratch.epoch;
        ls.byte_off = boff;
        ls.id_off = ioff;
        ls.n_ids = cnt as u32;
    }
    out_ptr.add(cnt)
}

/// Out-of-line general piece encoder for scalar-fallback / non-ASCII / tail pieces.
/// Inlined into `handle_single` (which is `#[inline(never)]`) to eliminate double-call overhead!
#[allow(dead_code)]
#[inline(always)]
unsafe fn encode_single_piece<const S47_SHIFT: u32>(
    model: &NeonModel,
    text: &[u8],
    ps: usize,
    e: usize,
    epoch_tag: u32,
    scratch: &mut NeonScratch,
    out: &mut Vec<u32>,
    out_start: *mut u32,
    out_ptr: *mut u32,
) -> *mut u32 {
    let len = e - ps;
    if len == 1 {
        *out_ptr = *model.byte2id.as_ptr().add(*text.as_ptr().add(ps) as usize);
        return out_ptr.add(1);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if len <= 15 {
        use std::arch::x86_64::*;
        let (lo, hi) = if ps + 16 <= text.len() {
            let raw = (text.as_ptr().add(ps) as *const u64).read_unaligned();
            let tail = (text.as_ptr().add(ps + 8) as *const u64).read_unaligned();
            #[cfg(target_feature = "bmi2")]
            let lo = _bzhi_u64(raw, (len as u32) << 3);
            #[cfg(not(target_feature = "bmi2"))]
            let lo = if len >= 8 { raw } else { raw & *LEN_MASK.get_unchecked(len) };
            #[cfg(target_feature = "bmi2")]
            let hi = _bzhi_u64(tail, (len as u32).saturating_sub(8) << 3) | ((len as u64) << 56);
            #[cfg(not(target_feature = "bmi2"))]
            let hi = (if len > 8 { tail & *LEN_MASK.get_unchecked(len - 8) } else { 0 }) | ((len as u64) << 56);
            (lo, hi)
        } else if len <= 7 {
            (load_u64_safe(text, ps, len), (len as u64) << 56)
        } else {
            load_u128_8_15_safe(text, ps, len)
        };
        match lookup_unified_1_15::<S47_SHIFT>(model, lo, hi) {
            UnifiedRes::Single(sid) => {
                *out_ptr = sid;
                return out_ptr.add(1);
            }
            UnifiedRes::Dual(id1, id2) => {
                *out_ptr = id1;
                *out_ptr.add(1) = id2;

                return out_ptr.add(2);
            }
            UnifiedRes::MissDef => {
                if len <= 7 {
                    return known_miss_2_7_cold::<S47_SHIFT>(model, text, ps, len, lo, epoch_tag, scratch, out_ptr);
                }
                if lo == 0x2020_2020_2020_2020u64
                    && (hi & 0x00FF_FFFF_FFFF_FFFF) == (0x2020_2020_2020_2020u64 & *LEN_MASK.get_unchecked(len - 8))
                {
                    let (off, cnt) = *model.space_run_meta.get_unchecked(len);
                    std::ptr::copy_nonoverlapping(model.space_run_ids.as_ptr().add(off as usize), out_ptr, cnt as usize);
                    return out_ptr.add(cnt as usize);
                }
                let h = crc32_u64(crc32_u64(0, lo), hi) as u32;
                let mb = scratch.memo815.get_unchecked_mut((h as usize) & MEMO815_MASK);
                for w in 0..2 {
                    let sl = mb.slots.get_unchecked(w);
                    if sl.k_lo == lo && sl.k_hi == hi && (sl.meta & !0xFu32) == epoch_tag {
                        let cnt = (sl.meta & 0xF) as usize;
                        if cnt <= 4 {
                            std::ptr::copy_nonoverlapping(sl.ids.as_ptr(), out_ptr, 4);
                            return out_ptr.add(cnt);
                        } else if cnt <= 8 {
                            std::ptr::copy_nonoverlapping(sl.ids.as_ptr(), out_ptr, 8);
                            return out_ptr.add(cnt);
                        } else if cnt <= 10 {
                            std::ptr::copy_nonoverlapping(sl.ids.as_ptr(), out_ptr, cnt);
                            return out_ptr.add(cnt);
                        } else {
                            let aoff = sl.ids[0] as usize;
                            let acnt = sl.ids[1] as usize;
                            std::ptr::copy_nonoverlapping(scratch.arena_ids.as_ptr().add(aoff), out_ptr, acnt);
                            return out_ptr.add(acnt);
                        }
                    }
                }
                let hi_bytes = hi & 0x00FF_FFFF_FFFF_FFFF;
                let cnt = if ((lo | hi_bytes) & 0x8080_8080_8080_8080) == 0 {
                    solve_tiny_8_15_ascii(model, lo, hi, len, out_ptr)
                } else {
                    let b0 = lo as u8;
                    let b1 = (lo >> 8) as u8;
                    if (0xE0..=0xEF).contains(&b0) || (0xE0..=0xEF).contains(&b1) {
                        encode_utf8_3b_seams_short::<S47_SHIFT>(model, text.get_unchecked(ps..ps + len), out_ptr)
                    } else {
                        solve_tiny_16_miss(model, text.get_unchecked(ps..ps + len), out_ptr)
                    }
                };
                let mb = scratch.memo815.get_unchecked_mut((h as usize) & MEMO815_MASK);
                let vic = if (mb.slots[0].meta & !0xFu32) != epoch_tag {
                    0usize
                } else if (mb.slots[1].meta & !0xFu32) != epoch_tag {
                    1usize
                } else {
                    let v = (mb.slots[0].victim & 1) as usize;
                    mb.slots[0].victim = mb.slots[0].victim.wrapping_add(1);
                    v
                };
                if cnt <= 10 {
                    let dst = mb.slots.get_unchecked_mut(vic);
                    dst.k_lo = lo;
                    dst.k_hi = hi;
                    dst.meta = epoch_tag | (cnt as u32);
                    std::ptr::copy_nonoverlapping(out_ptr, dst.ids.as_mut_ptr(), cnt);
                } else {
                    let sl = std::slice::from_raw_parts(out_ptr, cnt);
                    if let Some(aoff) = scratch.arena_push_ids(sl) {
                        let mb2 = scratch.memo815.get_unchecked_mut((h as usize) & MEMO815_MASK);
                        let dst = mb2.slots.get_unchecked_mut(vic);
                        dst.k_lo = lo;
                        dst.k_hi = hi;
                        dst.meta = epoch_tag | 15;
                        dst.ids[0] = aoff;
                        dst.ids[1] = cnt as u32;
                    }
                }
                return out_ptr.add(cnt);
            }
            UnifiedRes::MissOvf => {}
        }
    }
    if len <= 7 {
        let masked = load_u64_safe(text, ps, len);
        let hi = (masked >> S47_SHIFT) | (((len - 2) as u64) << (56 - S47_SHIFT));
        let h1 = crc32_u64(S47_SEED1, hi) as u32;
        let idx1 = ((masked as usize) ^ (h1 as usize)) & model.static47_mask;
        let id = lookup_static47(model, masked, hi, idx1);
        if id != NONE_ID {
            *out_ptr = id;
            return out_ptr.add(1);
        }
        return encode_miss_2_7_cold(model, text, ps, len, masked, hi, idx1, epoch_tag, scratch, out_ptr);
    }
    let safe16 = ps + 16 <= text.len();
    encode_piece_ge8_cold::<S47_SHIFT,false>(model, text, ps, e, safe16, epoch_tag, scratch, out, out_start, out_ptr)
}

#[cfg(all(not(neon_use_ends), target_arch = "x86_64", not(target_feature = "avx512bw"), target_feature = "avx2"))]
struct DirectBitmapEncoder<'a, const S47_SHIFT: u32> {
    model: &'a NeonModel,
    text: &'a [u8],
    tptr: *const u8,
    #[allow(dead_code)]
    tlen: usize,
    b2i: *const u32,
    epoch_tag: u32,
    scratch: &'a mut NeonScratch,
    out: &'a mut Vec<u32>,
    out_start: *mut u32,
    out_ptr: *mut u32,
    s: usize,
}

#[cfg(all(not(neon_use_ends), target_arch = "x86_64", not(target_feature = "avx512bw"), target_feature = "avx2"))]
impl<'a, const S47_SHIFT: u32> DirectBitmapEncoder<'a, S47_SHIFT> {
    /// Zero-stack-spill 3-arg cold method (Win64 ABI: rcx=self, rdx=ps, r8=e!)
    /// For `on_mask`, `e <= pos + 60` and `pos + 68 <= tlen`, so for `len in 8..=15`,
    /// `ps + 16 = e + (16 - len) <= e + 8 <= pos + 68 <= tlen` is mathematically guaranteed!
    #[inline(never)]
    unsafe fn known815(&mut self,ps:usize,len:usize,lo:u64,hi:u64,h:u32,out_ptr:*mut u32)->*mut u32{
        let e=ps+len;let model=self.model;let epoch_tag=self.epoch_tag;
        let text=self.text;let scratch=&mut *self.scratch;
        let mb = scratch.memo815.get_unchecked_mut((h as usize) & MEMO815_MASK);
        for w in 0..2 {
            let sl = mb.slots.get_unchecked(w);
            if sl.k_lo == lo && sl.k_hi == hi && (sl.meta & !0xFu32) == epoch_tag {
                let cnt = (sl.meta & 0xF) as usize;
                if cnt <= 4 {
                    std::ptr::copy_nonoverlapping(sl.ids.as_ptr(), out_ptr, 4);
                    return out_ptr.add(cnt);
                } else if cnt <= 8 {
                    std::ptr::copy_nonoverlapping(sl.ids.as_ptr(), out_ptr, 8);
                    return out_ptr.add(cnt);
                } else if cnt <= 10 {
                    std::ptr::copy_nonoverlapping(sl.ids.as_ptr(), out_ptr, cnt);
                    return out_ptr.add(cnt);
                } else {
                    let aoff = sl.ids[0] as usize;
                    let acnt = sl.ids[1] as usize;
                    std::ptr::copy_nonoverlapping(scratch.arena_ids.as_ptr().add(aoff), out_ptr, acnt);
                    return out_ptr.add(acnt);
                }
            }
        }
        let hi_bytes = hi & 0x00FF_FFFF_FFFF_FFFF;
        let cnt = if ((lo | hi_bytes) & 0x8080_8080_8080_8080) == 0 {
            solve_tiny_8_15_ascii(model, lo, hi, len, out_ptr)
        } else {
            let b0 = lo as u8;
            let b1 = (lo >> 8) as u8;
            if (0xE0..=0xEF).contains(&b0) || (0xE0..=0xEF).contains(&b1) {
                encode_utf8_3b_seams_short::<S47_SHIFT>(model, text.get_unchecked(ps..e), out_ptr)
            } else {
                solve_tiny_16_miss(model, text.get_unchecked(ps..e), out_ptr)
            }
        };
        let mb = scratch.memo815.get_unchecked_mut((h as usize) & MEMO815_MASK);
        let vic = if (mb.slots[0].meta & !0xFu32) != epoch_tag {
            0usize
        } else if (mb.slots[1].meta & !0xFu32) != epoch_tag {
            1usize
        } else {
            let v = (mb.slots[0].victim & 1) as usize;
            mb.slots[0].victim = mb.slots[0].victim.wrapping_add(1);
            v
        };
        if cnt <= 10 {
            let dst = mb.slots.get_unchecked_mut(vic);
            dst.k_lo = lo;
            dst.k_hi = hi;
            dst.meta = epoch_tag | (cnt as u32);
            std::ptr::copy_nonoverlapping(out_ptr, dst.ids.as_mut_ptr(), cnt);
        } else {
            let sl = std::slice::from_raw_parts(out_ptr, cnt);
            if let Some(aoff) = scratch.arena_push_ids(sl) {
                let mb2 = scratch.memo815.get_unchecked_mut((h as usize) & MEMO815_MASK);
                let dst = mb2.slots.get_unchecked_mut(vic);
                dst.k_lo = lo;
                dst.k_hi = hi;
                dst.meta = epoch_tag | 15;
                dst.ids[0] = aoff;
                dst.ids[1] = cnt as u32;
            }
        }
        return out_ptr.add(cnt);
    }
    #[inline(never)]
    unsafe fn handle_ge8(&mut self, ps: usize, e: usize) {
        self.out_ptr = encode_piece_ge8_cold::<S47_SHIFT,true>(
            self.model, self.text, ps, e, true,
            self.epoch_tag, self.scratch, self.out, self.out_start, self.out_ptr,
        );
    }

    /// Zero-stack-spill 2-arg cold method (Win64 ABI: rcx=self, rdx=e!)
    #[inline(never)]
    unsafe fn no_reprobe(&mut self,ps:usize,len:usize)->*mut u32{
        use std::arch::x86_64::*;
        let raw=(self.tptr.add(ps) as *const u64).read_unaligned();
        if len<=7 {
            if len==1 {*self.out_ptr=self.model.byte2id[raw as u8 as usize];return self.out_ptr.add(1);}
            let masked=_bzhi_u64(raw,(len as u32)<<3);
            return known_miss_2_7_cold::<S47_SHIFT>(self.model,self.text,ps,len,masked,self.epoch_tag,self.scratch,self.out_ptr);
        }
        let tail=(self.tptr.add(ps+8) as *const u64).read_unaligned();
        let hi=_bzhi_u64(tail,((len-8) as u32)<<3)|((len as u64)<<56);
        let h=crc32_u64(crc32_u64(0,raw),hi) as u32;
        self.known815(ps,len,raw,hi,h,self.out_ptr)
    }
    #[inline(never)]
    unsafe fn handle_single(&mut self, e: usize) {
        let ps = self.s;
        self.s = e;
        self.out_ptr = encode_single_piece::<S47_SHIFT>(
            self.model, self.text, ps, e, self.epoch_tag, self.scratch, self.out, self.out_start, self.out_ptr,
        );
    }
}

#[cfg(all(not(neon_use_ends), target_arch = "x86_64", not(target_feature = "avx512bw"), target_feature = "avx2"))]
impl<'a, const S47_SHIFT: u32> BitmapConsumer for DirectBitmapEncoder<'a, S47_SHIFT> {
    #[inline(always)]
    unsafe fn separator(&mut self,e:usize,cp:u32){
        if cp<256 || cp>>8==32 {
            let id=self.model.sep[((cp&255) as usize)+if cp<256 {0}else{256}];
            if id!=NONE_ID {
                *self.out_ptr=id;self.out_ptr=self.out_ptr.add(1);self.s=e;return;
            }
        }
        self.handle_single(e);
    }
    #[inline(always)]
    unsafe fn decimal(&mut self, e: usize, k: usize) {
        if e - self.s == 1 {
            *self.out_ptr = *self.b2i.add(b'0' as usize + k);
            self.out_ptr = self.out_ptr.add(1);
            self.s = e;
        } else if self.model.has_decimal_fast {
            *self.out_ptr = *self.model.decimal.get_unchecked(k) as u32;
            self.out_ptr = self.out_ptr.add(1);
            self.s = e;
        } else {
            self.handle_single(e);
        }
    }
    #[inline(always)]
    unsafe fn on_mask(&mut self, base: usize, mut cuts: u64) {
        use std::arch::x86_64::*;
        let tptr = self.tptr;
        let mut s = self.s;
        let mut out_ptr = self.out_ptr;
        while cuts != 0 {
            let tz = cuts.trailing_zeros() as usize;
            cuts &= cuts - 1;
            let e = base + tz + 1;
            let ps = s;
            let len = e - ps;
            s = e;
            #[cfg(neon_v28_direct_full)]
            {
                let _ = (tptr, len);
                self.s = ps;
                self.out_ptr = out_ptr;
                self.handle_single(e);
                out_ptr = self.out_ptr;
                continue;
            }
            #[cfg(not(neon_v28_direct_full))]
            {
                // Every active cut ends at or before base+60, ps<=base+59 and base+75<=len.
                if len<=15 {
                    let raw=(tptr.add(ps) as *const u64).read_unaligned();
                    let tail=(tptr.add(ps+8) as *const u64).read_unaligned();
                    let lo=_bzhi_u64(raw,(len as u32)<<3);
                    let hi=_bzhi_u64(tail,(len as u32).saturating_sub(8)<<3) | ((len as u64)<<56);
                    let offset=crc32_u64(0,lo^hi) as usize & (((1usize<<(S47_SHIFT+2))-1)<<6);
                    let u=&*self.model.unified.as_ptr().cast::<u8>().add(offset).cast::<crate::model::Unified>();
                    let av=_mm256_load_si256((u as *const crate::model::Unified).cast());
                    let bv=_mm256_loadu_si256((u as *const crate::model::Unified).cast::<u64>().add(3).cast());
                    let eq=_mm256_and_si256(_mm256_cmpeq_epi64(av,_mm256_set1_epi64x(lo as i64)),_mm256_cmpeq_epi64(bv,_mm256_set1_epi64x(hi as i64)));
                    let hits=(_mm256_movemask_pd(_mm256_castsi256_pd(eq)) as u32)&7;
                    if hits!=0 {
                        let slot = hits.trailing_zeros() as usize;
                        let raw_id = *u.ids.get_unchecked(slot);
                        if (raw_id as i32) >= 0 {
                            *out_ptr = raw_id;
                            out_ptr = out_ptr.add(1);
                            continue;
                        }
                        let id1 = raw_id & 0x3_FFFF;
                        let id2 = ((raw_id >> 18) & 0x1FFF) | (((u.full >> (1 + slot * 5)) & 0x1F) << 13);
                        *out_ptr = id1;
                        *out_ptr.add(1) = id2;
                        out_ptr = out_ptr.add(2);

                        continue;
                    }
                    if (u.full & 1)==0{
                        self.out_ptr=out_ptr;
                        out_ptr=self.no_reprobe(ps,len);continue;
                    }
                    self.s=ps;self.out_ptr=out_ptr;
                    self.handle_single(e);
                    out_ptr=self.out_ptr;continue;
                }
                self.out_ptr = out_ptr;
                self.handle_ge8(ps, e);
                out_ptr = self.out_ptr;
            }
        }
        self.s = s;
        self.out_ptr = out_ptr;
    }

    #[inline(always)]
    unsafe fn on_single(&mut self, e: usize) {
        let ps = self.s;
        if e - ps == 1 {
            *self.out_ptr = *self.b2i.add(*self.tptr.add(ps) as usize);
            self.out_ptr = self.out_ptr.add(1);
            self.s = e;
            return;
        }
        self.handle_single(e);
    }
}

#[cfg(all(not(neon_use_ends), target_arch = "x86_64", not(target_feature = "avx512bw"), target_feature = "avx2"))]
fn encode_into_bitmap_impl<const IS_O200K: bool, const SINGLE_DIGIT: bool, const S47_SHIFT: u32>(
    model: &NeonModel,
    text: &[u8],
    out: &mut Vec<u32>,
    scratch: &mut NeonScratch,
) -> usize {
    let tlen = text.len();
    out.clear();
    if tlen == 0 {
        return 0;
    }
    out.reserve(tlen + 16);
    let out_start = out.as_mut_ptr();
    let mut enc = DirectBitmapEncoder::<S47_SHIFT> {
        model,
        text,
        tptr: text.as_ptr(),
        tlen,
        b2i: model.byte2id.as_ptr(),
        epoch_tag: scratch.epoch << 4,
        scratch,
        out,
        out_start,
        out_ptr: out_start,
        s: 0,
    };
    unsafe {
        scan_avx2_with_consumer::<IS_O200K, SINGLE_DIGIT, _>(text, &mut enc);
        let total = enc.out_ptr.offset_from(out_start) as usize;
        enc.out.set_len(total);
        total
    }
}

pub fn encode_into(model: &NeonModel, text: &[u8], out: &mut Vec<u32>, scratch: &mut NeonScratch) -> usize {
    #[cfg(all(not(neon_use_ends), target_arch = "x86_64", not(target_feature = "avx512bw"), target_feature = "avx2"))]
    {
        return match (model.pattern, model.static47_shift) {
            (PatternKind::Cl100k, 15) => encode_into_bitmap_impl::<false, false, 15>(model, text, out, scratch),
            (PatternKind::Cl100k, _) => encode_into_bitmap_impl::<false, false, 16>(model, text, out, scratch),
            (PatternKind::O200k, 15) => encode_into_bitmap_impl::<true, false, 15>(model, text, out, scratch),
            (PatternKind::O200k, _) => encode_into_bitmap_impl::<true, false, 16>(model, text, out, scratch),
            (PatternKind::Qwen2, 15) => encode_into_bitmap_impl::<false, true, 15>(model, text, out, scratch),
            (PatternKind::Qwen2, _) => encode_into_bitmap_impl::<false, true, 16>(model, text, out, scratch),
        };
    }
    #[cfg(not(all(not(neon_use_ends), target_arch = "x86_64", not(target_feature = "avx512bw"), target_feature = "avx2")))]
    match model.static47_shift {
        15 => encode_into_impl::<15>(model, text, out, scratch),
        16 => encode_into_impl::<16>(model, text, out, scratch),
        _ => encode_into_impl::<16>(model, text, out, scratch),
    }
}

#[allow(dead_code)]
fn encode_into_impl<const S47_SHIFT: u32>(
    model: &NeonModel,
    text: &[u8],
    out: &mut Vec<u32>,
    scratch: &mut NeonScratch,
) -> usize {
    let tlen = text.len();
    out.clear();
    if tlen == 0 {
        return 0;
    }
    // Single-pass exact worst-case reserve: at most 1 token per input byte + 16 scratch slop for constant-width SIMD stores
    out.reserve(tlen + 16);

    let epoch_tag = scratch.epoch << 4;
    let b2i = model.byte2id.as_ptr();
    let ex2 = model.exact2.as_ptr();
    let s47_mask = model.static47_mask;
    let tptr = text.as_ptr();
    let safe_end16 = tlen.saturating_sub(16);
    let mut out_ptr = out.as_mut_ptr();
    let out_start = out_ptr;

    let mut pos = 0usize;
    let mut s = 0usize;

    while pos < tlen {
        let (np, next_pos) = scan_chunk(model.pattern, text, pos, &mut scratch.ends);
        debug_assert!(np > 0 && next_pos > pos);
        pos = next_pos;
        let fast_batch = pos <= safe_end16;

        for i in 0..np {
            let e = unsafe { *scratch.ends.get_unchecked(i) as usize };
            let ps = s;
            debug_assert!(e > ps && e <= tlen);
            let len = e - ps;
            s = e;

            unsafe {
                #[cfg(neon_len_le2)]
                if len <= 2 {
                    if len == 1 {
                        *out_ptr = *b2i.add(*tptr.add(ps) as usize);
                        out_ptr = out_ptr.add(1);
                    } else {
                        let u = (tptr.add(ps) as *const u16).read_unaligned() as usize;
                        let ex = *ex2.add(u);
                        if ex != NONE_ID {
                            #[cfg(not(neon_no_cert4))]
                            { *out_ptr = ex >> 4; }
                            #[cfg(neon_no_cert4)]
                            { *out_ptr = ex >> 2; }
                            out_ptr = out_ptr.add(1);
                        } else {
                            *out_ptr = *b2i.add(u & 0xFF);
                            *out_ptr.add(1) = *b2i.add(u >> 8);
                            out_ptr = out_ptr.add(2);
                        }
                    }
                    continue;
                }
                #[cfg(not(neon_len_le2))]
                if len == 1 {
                    *out_ptr = *b2i.add(*tptr.add(ps) as usize);
                    out_ptr = out_ptr.add(1);
                    continue;
                }
                if len <= 7 {
                    // W7 Direct Low-Bits Addressing (zero LEN_MASK / LEN_TAG47 table loads on static hit!):
                    // Since len >= 2 and S47_SHIFT <= 16, low S47_SHIFT bits of `w` are 100% valid raw bytes.
                    // Full `k59` is only reconstructed on static miss!
                    let (masked, hi, idx1) = if fast_batch {
                        let w = (tptr.add(ps) as *const u64).read_unaligned();
                        #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
                        let masked = core::arch::x86_64::_bzhi_u64(w, (len as u32) << 3);
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
                        let masked = w & ((!0u64) >> (64 - (len << 3)));
                        let hi = (masked >> S47_SHIFT) | (((len - 2) as u64) << (56 - S47_SHIFT));
                        let h1 = crc32_u64(S47_SEED1, hi) as u32;
                        let idx1 = ((w as usize) ^ (h1 as usize)) & s47_mask;
                        (masked, hi, idx1)
                    } else {
                        let masked = load_u64_safe(text, ps, len);
                        let hi = (masked >> S47_SHIFT) | (((len - 2) as u64) << (56 - S47_SHIFT));
                        let h1 = crc32_u64(S47_SEED1, hi) as u32;
                        let idx1 = ((masked as usize) ^ (h1 as usize)) & s47_mask;
                        (masked, hi, idx1)
                    };
                    let id = lookup_static47(model, masked, hi, idx1);
                    if id != NONE_ID {
                        *out_ptr = id;
                        out_ptr = out_ptr.add(1);
                        continue;
                    }
                    if len == 2 {
                        *out_ptr = *b2i.add((masked & 0xFF) as usize);
                        *out_ptr.add(1) = *b2i.add(((masked >> 8) & 0xFF) as usize);
                        out_ptr = out_ptr.add(2);
                        continue;
                    }
                    if len == 3 {
                        let b0 = (masked & 0xFF) as usize;
                        let b1 = ((masked >> 8) & 0xFF) as usize;
                        let b2 = ((masked >> 16) & 0xFF) as usize;
                        // Exact Closed-Form 3-Byte Resolution Theorem:
                        // No 3-byte token exists, so at most 1 merge can happen!
                        let p01 = *ex2.add(b0 | (b1 << 8));
                        let p12 = *ex2.add(b1 | (b2 << 8));
                        if p01 == NONE_ID && p12 == NONE_ID {
                            *out_ptr = *b2i.add(b0);
                            *out_ptr.add(1) = *b2i.add(b1);
                            *out_ptr.add(2) = *b2i.add(b2);
                            out_ptr = out_ptr.add(3);
                        } else if p01 <= p12 {
                            #[cfg(not(neon_no_cert4))]
                            { *out_ptr = p01 >> 4; }
                            #[cfg(neon_no_cert4)]
                            { *out_ptr = p01 >> 2; }
                            *out_ptr.add(1) = *b2i.add(b2);
                            out_ptr = out_ptr.add(2);
                        } else {
                            *out_ptr = *b2i.add(b0);
                            #[cfg(not(neon_no_cert4))]
                            { *out_ptr.add(1) = p12 >> 4; }
                            #[cfg(neon_no_cert4)]
                            { *out_ptr.add(1) = p12 >> 2; }
                            out_ptr = out_ptr.add(2);
                        }
                        continue;
                    }
                    // Static miss on 4..=7B: reconstruct full k59 ONLY here!
                    let k59 = masked | (((len - 2) as u64) << 56);
                    // 4..=7B static miss: probe L2-resident 2-way epoch-tagged memo47 using SAME idx1 & k59!
                    let mb = scratch.memo47.get_unchecked_mut(idx1 & MEMO47_MASK);
                    let mut hit = false;
                    for w in 0..2 {
                        if mb.keys[w] == k59 && (mb.meta[w] & !0xFu32) == epoch_tag {
                            let cnt = (mb.meta[w] & 0xF) as usize;
                            if cnt <= 4 {
                                std::ptr::copy_nonoverlapping(mb.ids[w].as_ptr(), out_ptr, 4);
                                out_ptr = out_ptr.add(cnt);
                            } else {
                                let aoff = mb.ids[w][0] as usize;
                                let acnt = mb.ids[w][1] as usize;
                                std::ptr::copy_nonoverlapping(scratch.arena_ids.as_ptr().add(aoff), out_ptr, acnt);
                                out_ptr = out_ptr.add(acnt);
                            }
                            hit = true;
                            break;
                        }
                    }
                    if hit {
                        continue;
                    }
                    // True first-miss solve: register-resident parallel ASCII path from k59
                    #[cfg(not(neon_no_regk59))]
                    let cnt = if (k59 & 0x0080_8080_8080_8080) == 0 {
                        solve_tiny_4_7_ascii(model, k59, len, out_ptr)
                    } else {
                        solve_tiny_16_miss(model, text.get_unchecked(ps..e), out_ptr)
                    };
                    #[cfg(neon_no_regk59)]
                    let cnt = solve_tiny_16(model, text.get_unchecked(ps..e), out_ptr);
                    let vic = if (mb.meta[0] & !0xFu32) != epoch_tag {
                        0usize
                    } else if (mb.meta[1] & !0xFu32) != epoch_tag {
                        1usize
                    } else {
                        let v = (mb.victim & 1) as usize;
                        mb.victim = mb.victim.wrapping_add(1);
                        v
                    };
                    if cnt <= 4 {
                        mb.keys[vic] = k59;
                        mb.meta[vic] = epoch_tag | (cnt as u32);
                        for j in 0..cnt {
                            mb.ids[vic][j] = *out_ptr.add(j);
                        }
                    } else {
                        let sl = std::slice::from_raw_parts(out_ptr, cnt);
                        if let Some(aoff) = scratch.arena_push_ids(sl) {
                            let mb2 = scratch.memo47.get_unchecked_mut(idx1 & MEMO47_MASK);
                            mb2.keys[vic] = k59;
                            mb2.meta[vic] = epoch_tag | 15;
                            mb2.ids[vic][0] = aoff;
                            mb2.ids[vic][1] = cnt as u32;
                        }
                    }
                    out_ptr = out_ptr.add(cnt);
                    continue;
                }
                if len <= 15 {
                    let (lo, hi) = if fast_batch {
                        let lo = (tptr.add(ps) as *const u64).read_unaligned();
                        let rem = len - 8;
                        let hi_raw = (tptr.add(ps + 8) as *const u64).read_unaligned() & *LEN_MASK.get_unchecked(rem);
                        (lo, hi_raw | ((len as u64) << 56))
                    } else {
                        load_u128_8_15_safe(text, ps, len)
                    };
                    let h = crc32_u64(crc32_u64(0, lo), hi) as u32;
                    let id = lookup_static815(model, lo, hi, h);
                    if id != NONE_ID {
                        *out_ptr = id;
                        out_ptr = out_ptr.add(1);
                        continue;
                    }
                    // Static miss: probe 2-way 10-ID-inline memo815 using SAME h, lo, hi!
                    let mb = scratch.memo815.get_unchecked_mut((h as usize) & MEMO815_MASK);
                    let mut hit815 = false;
                    for w in 0..2 {
                        let sl = mb.slots.get_unchecked(w);
                        if sl.k_lo == lo && sl.k_hi == hi && (sl.meta & !0xFu32) == epoch_tag {
                            let cnt = (sl.meta & 0xF) as usize;
                            if cnt <= 4 {
                                // Constant-width 16-byte SIMD store (zero variable-length memcpy / branch tree!)
                                std::ptr::copy_nonoverlapping(sl.ids.as_ptr(), out_ptr, 4);
                                out_ptr = out_ptr.add(cnt);
                            } else if cnt <= 8 {
                                std::ptr::copy_nonoverlapping(sl.ids.as_ptr(), out_ptr, 8);
                                out_ptr = out_ptr.add(cnt);
                            } else if cnt <= 10 {
                                std::ptr::copy_nonoverlapping(sl.ids.as_ptr(), out_ptr, cnt);
                                out_ptr = out_ptr.add(cnt);
                            } else {
                                let aoff = sl.ids[0] as usize;
                                let acnt = sl.ids[1] as usize;
                                std::ptr::copy_nonoverlapping(scratch.arena_ids.as_ptr().add(aoff), out_ptr, acnt);
                                out_ptr = out_ptr.add(acnt);
                            }
                            hit815 = true;
                            break;
                        }
                    }
                    if hit815 {
                        continue;
                    }
                    // Static+memo815 miss:
                    // 1) Pure ASCII (63.5%-67.6% of all 8..=15B misses): register-resident solve directly from (lo, hi)!
                    // 2) Non-ASCII 3B UTF-8 at offset 0 or 1: lean 3-arg short seam decomposer (zero spill!).
                    let hi_bytes = hi & 0x00FF_FFFF_FFFF_FFFF;
                    #[cfg(not(neon_no_reg815))]
                    let is_ascii815 = ((lo | hi_bytes) & 0x8080_8080_8080_8080) == 0;
                    #[cfg(neon_no_reg815)]
                    let is_ascii815 = false;
                    let cnt = if is_ascii815 {
                        solve_tiny_8_15_ascii(model, lo, hi, len, out_ptr)
                    } else {
                        let b0 = lo as u8;
                        let b1 = (lo >> 8) as u8;
                        #[cfg(not(neon_no_short3b))]
                        let use_3b = (0xE0..=0xEF).contains(&b0) || (0xE0..=0xEF).contains(&b1);
                        #[cfg(neon_no_short3b)]
                        let use_3b = false;
                        if use_3b {
                            encode_utf8_3b_seams_short::<S47_SHIFT>(model, text.get_unchecked(ps..e), out_ptr)
                        } else {
                            solve_tiny_16_miss(model, text.get_unchecked(ps..e), out_ptr)
                        }
                    };
                    let mb = scratch.memo815.get_unchecked_mut((h as usize) & MEMO815_MASK);
                    let vic = if (mb.slots[0].meta & !0xFu32) != epoch_tag {
                        0usize
                    } else if (mb.slots[1].meta & !0xFu32) != epoch_tag {
                        1usize
                    } else {
                        let v = (mb.slots[0].victim & 1) as usize;
                        mb.slots[0].victim = mb.slots[0].victim.wrapping_add(1);
                        v
                    };
                    if cnt <= 10 {
                        let dst = mb.slots.get_unchecked_mut(vic);
                        dst.k_lo = lo;
                        dst.k_hi = hi;
                        dst.meta = epoch_tag | (cnt as u32);
                        std::ptr::copy_nonoverlapping(out_ptr, dst.ids.as_mut_ptr(), cnt);
                    } else {
                        let sl = std::slice::from_raw_parts(out_ptr, cnt);
                        if let Some(aoff) = scratch.arena_push_ids(sl) {
                            let mb2 = scratch.memo815.get_unchecked_mut((h as usize) & MEMO815_MASK);
                            let dst = mb2.slots.get_unchecked_mut(vic);
                            dst.k_lo = lo;
                            dst.k_hi = hi;
                            dst.meta = epoch_tag | 15;
                            dst.ids[0] = aoff;
                            dst.ids[1] = cnt as u32;
                        }
                    }
                    out_ptr = out_ptr.add(cnt);
                    continue;
                }

                // len >= 16: pure space-run fast table, then O(1) static16p, then long_tbl cache
                let piece = text.get_unchecked(ps..e);
                if len <= 256 && *tptr.add(ps) == b' ' && piece.iter().all(|&b| b == b' ') {
                    let (off, cnt) = *model.space_run_meta.get_unchecked(len);
                    std::ptr::copy_nonoverlapping(model.space_run_ids.as_ptr().add(off as usize), out_ptr, cnt as usize);
                    out_ptr = out_ptr.add(cnt as usize);
                    continue;
                }
                let h = hash_long(piece);
                let sid = model.lookup_static16p(piece, h);
                if sid != NONE_ID {
                    *out_ptr = sid;
                    out_ptr = out_ptr.add(1);
                    continue;
                }
                let lb = scratch.long_tbl.get_unchecked((h as usize) & LONG_MASK);
                let mut hit_cnt = 0usize;
                for w in 0..2 {
                    let ls = lb.slots.get_unchecked(w);
                    if ls.epoch == scratch.epoch && ls.hash == h && ls.len as usize == len {
                        let boff = ls.byte_off as usize;
                        if scratch.arena_bytes.get_unchecked(boff..boff + len) == piece {
                            let ioff = ls.id_off as usize;
                            hit_cnt = ls.n_ids as usize;
                            std::ptr::copy_nonoverlapping(scratch.arena_ids.as_ptr().add(ioff), out_ptr, hit_cnt);
                            break;
                        }
                    }
                }
                if hit_cnt != 0 {
                    out_ptr = out_ptr.add(hit_cnt);
                    continue;
                }
                let b0 = *tptr.add(ps);
                let b1 = *tptr.add(ps + 1);
                let cnt = if (0xE0..=0xEF).contains(&b0) || (0xE0..=0xEF).contains(&b1) {
                    let cur_off = out_ptr.offset_from(out_start) as usize;
                    let c = encode_utf8_3b_seams::<S47_SHIFT>(model, piece, scratch, out, out_start, out_ptr);
                    out_ptr = out.as_mut_ptr().add(cur_off);
                    c
                } else if len == 16 {
                    solve_tiny_16_miss(model, piece, out_ptr)
                } else if len <= 256 {
                    if let Some(c) = solve_medium_128(model, piece, out_ptr) {
                        c
                    } else {
                        let cur_len = out_ptr.offset_from(out_start) as usize;
                        out.set_len(cur_len);
                        let c = solve_long_general(model, piece, scratch, out);
                        out_ptr = out.as_mut_ptr().add(cur_len);
                        c
                    }
                } else {
                    let cur_len = out_ptr.offset_from(out_start) as usize;
                    out.set_len(cur_len);
                    let c = solve_long_general(model, piece, scratch, out);
                    out_ptr = out.as_mut_ptr().add(cur_len);
                    c
                };
                let sl = std::slice::from_raw_parts(out_ptr, cnt);
                if let Some((boff, ioff)) = scratch.arena_push_long(piece, sl) {
                    let lbm = scratch.long_tbl.get_unchecked_mut((h as usize) & LONG_MASK);
                    let vic = (lbm.victim & 1) as usize;
                    lbm.victim = lbm.victim.wrapping_add(1);
                    let ls = lbm.slots.get_unchecked_mut(vic);
                    ls.hash = h;
                    ls.len = len as u32;
                    ls.epoch = scratch.epoch;
                    ls.byte_off = boff;
                    ls.id_off = ioff;
                    ls.n_ids = cnt as u32;
                }
                out_ptr = out_ptr.add(cnt);
            }
        }
    }

    let total = unsafe { out_ptr.offset_from(out_start) as usize };
    unsafe { out.set_len(total); }
    total
}

/// Hard-capacity bounded output contract (C-ABI safe):
/// Writes at most `out.len()` token IDs without ever touching memory outside `out`.
/// Returns `Ok(n)` if all `n` tokens fit, or `Err(n)` with exact required length `n` on short capacity.
pub fn encode_into_slice(
    model: &NeonModel,
    text: &[u8],
    out: &mut [u32],
    scratch: &mut NeonScratch,
) -> Result<usize, usize> {
    if text.is_empty() {
        return Ok(0);
    }
    let mut tmp = Vec::new();
    let n = encode_into(model, text, &mut tmp, scratch);
    if n > out.len() {
        return Err(n);
    }
    out[..n].copy_from_slice(&tmp[..n]);
    Ok(n)
}

#[inline(always)]
unsafe fn known_miss_2_7_cold<const S47_SHIFT: u32>(
    model: &NeonModel,
    text: &[u8],
    ps: usize,
    len: usize,
    masked: u64,
    epoch_tag: u32,
    scratch: &mut NeonScratch,
    out_ptr: *mut u32,
) -> *mut u32 {
    let b2i = model.byte2id.as_ptr();
    if len == 2 {
        *out_ptr = *b2i.add((masked & 0xFF) as usize);
        *out_ptr.add(1) = *b2i.add(((masked >> 8) & 0xFF) as usize);
        return out_ptr.add(2);
    }
    if len == 3 {
        let ex2 = model.exact2.as_ptr();
        let b0 = (masked & 0xFF) as usize;
        let b1b = ((masked >> 8) & 0xFF) as usize;
        let b2b = ((masked >> 16) & 0xFF) as usize;
        let p01 = *ex2.add(b0 | (b1b << 8));
        let p12 = *ex2.add(b1b | (b2b << 8));
        if p01 == NONE_ID && p12 == NONE_ID {
            *out_ptr = *b2i.add(b0);
            *out_ptr.add(1) = *b2i.add(b1b);
            *out_ptr.add(2) = *b2i.add(b2b);
            return out_ptr.add(3);
        } else if p01 <= p12 {
            #[cfg(not(neon_no_cert4))]
            { *out_ptr = p01 >> 4; }
            #[cfg(neon_no_cert4)]
            { *out_ptr = p01 >> 2; }
            *out_ptr.add(1) = *b2i.add(b2b);
            return out_ptr.add(2);
        } else {
            *out_ptr = *b2i.add(b0);
            #[cfg(not(neon_no_cert4))]
            { *out_ptr.add(1) = p12 >> 4; }
            #[cfg(neon_no_cert4)]
            { *out_ptr.add(1) = p12 >> 2; }
            return out_ptr.add(2);
        }
    }
    let s_hi = (masked >> S47_SHIFT) | (((len - 2) as u64) << (56 - S47_SHIFT));
    let h1 = crc32_u64(S47_SEED1, s_hi) as u32;
    let idx1 = ((masked as usize) ^ (h1 as usize)) & model.static47_mask;
    let k59 = masked | (((len - 2) as u64) << 56);
    let mb = scratch.memo47.get_unchecked_mut(idx1 & MEMO47_MASK);
    for w in 0..2 {
        if mb.keys[w] == k59 && (mb.meta[w] & !0xFu32) == epoch_tag {
            let cnt = (mb.meta[w] & 0xF) as usize;
            if cnt <= 4 {
                std::ptr::copy_nonoverlapping(mb.ids[w].as_ptr(), out_ptr, 4);
                return out_ptr.add(cnt);
            } else {
                let aoff = mb.ids[w][0] as usize;
                let acnt = mb.ids[w][1] as usize;
                std::ptr::copy_nonoverlapping(scratch.arena_ids.as_ptr().add(aoff), out_ptr, acnt);
                return out_ptr.add(acnt);
            }
        }
    }
    let cnt = if (k59 & 0x0080_8080_8080_8080) == 0 {
        solve_tiny_4_7_ascii(model, k59, len, out_ptr)
    } else if let Some(c) = try_emit_closed_pm3_miss(model, text.as_ptr(), ps, len, out_ptr) {
        c
    } else {
        solve_tiny_16_miss(model, text.get_unchecked(ps..ps + len), out_ptr)
    };
    let vic = if (mb.meta[0] & !0xFu32) != epoch_tag {
        0usize
    } else if (mb.meta[1] & !0xFu32) != epoch_tag {
        1usize
    } else {
        let v = (mb.victim & 1) as usize;
        mb.victim = mb.victim.wrapping_add(1);
        v
    };
    if cnt <= 4 {
        mb.keys[vic] = k59;
        mb.meta[vic] = epoch_tag | (cnt as u32);
        for j in 0..cnt {
            mb.ids[vic][j] = *out_ptr.add(j);
        }
    } else {
        let sl = std::slice::from_raw_parts(out_ptr, cnt);
        if let Some(aoff) = scratch.arena_push_ids(sl) {
            let mb2 = scratch.memo47.get_unchecked_mut(idx1 & MEMO47_MASK);
            mb2.keys[vic] = k59;
            mb2.meta[vic] = epoch_tag | 15;
            mb2.ids[vic][0] = aoff;
            mb2.ids[vic][1] = cnt as u32;
        }
    }
    out_ptr.add(cnt)
}


