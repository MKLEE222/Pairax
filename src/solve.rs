// solve.rs: NeonScratch (O(1)-reset epoch-tagged inline-ID caches) + NeonSolve (exact2 Wave-0 + pair-wave BPE solver)
#[cfg(not(neon_no_cert4))]
use crate::model::{
    crc32_u64, pm3_other_bit, NeonModel, NONE_ID, PAIR_FLAG_NO_L_ATOM, PAIR_FLAG_NO_L_COMP,
    PAIR_FLAG_NO_R_ATOM, PAIR_FLAG_NO_R_COMP, PM3_NONE_ID,
};
#[cfg(neon_no_cert4)]
use crate::model::{
    crc32_u64, pm3_other_bit, NeonModel, NONE_ID, PAIR_FLAG_NO_LEFT, PAIR_FLAG_NO_RIGHT,
    PM3_NONE_ID,
};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[cfg(all(not(neon_memo_compact), not(neon_memo_layered)))]
pub const MEMO47_BUCKETS: usize = 16384; // 16384 * 64B (2-way = 32,768 slots) = 1 MiB
#[cfg(any(neon_memo_compact, neon_memo_layered))]
pub const MEMO47_BUCKETS: usize = 4096; // 4096 * 64B (2-way = 8,192 slots) = 256 KiB
pub const MEMO47_MASK: usize = MEMO47_BUCKETS - 1;

#[cfg(all(not(neon_memo_compact), not(neon_memo_layered)))]
pub const MEMO815_BUCKETS: usize = 8192; // 8192 * 128B (2-way = 16,384 slots) = 1 MiB
#[cfg(neon_memo_layered)]
pub const MEMO815_BUCKETS: usize = 4096; // 4096 * 128B (2-way = 8,192 slots) = 512 KiB (layered)
#[cfg(neon_memo_compact)]
pub const MEMO815_BUCKETS: usize = 2048; // 2048 * 128B (2-way = 4,096 slots) = 256 KiB
pub const MEMO815_MASK: usize = MEMO815_BUCKETS - 1;

pub const LONG_BUCKETS: usize = 2048; // 2048 * 64B (2-way = 4,096 slots) = 128 KiB
pub const LONG_MASK: usize = LONG_BUCKETS - 1;

const ARENA_BYTES_MAX: usize = 4 * 1024 * 1024;
const ARENA_IDS_MAX: usize = 2 * 1024 * 1024;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Memo47Bucket {
    pub keys: [u64; 2],
    pub meta: [u32; 2], // (epoch << 4) | count (1..=4 inline, 15 = arena)
    pub ids: [[u32; 4]; 2],
    pub victim: u32,
    pub _pad: u32,
}

impl Default for Memo47Bucket {
    fn default() -> Self {
        Self { keys: [0; 2], meta: [0; 2], ids: [[0; 4]; 2], victim: 0, _pad: 0 }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Memo815Slot {
    pub k_lo: u64,
    pub k_hi: u64,
    pub meta: u32, // (epoch << 4) | count (1..=10 inline, 15 = arena)
    pub victim: u32,
    pub ids: [u32; 10],
}

impl Default for Memo815Slot {
    fn default() -> Self {
        Self { k_lo: 0, k_hi: 0, meta: 0, victim: 0, ids: [0; 10] }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub struct Memo815Bucket {
    pub slots: [Memo815Slot; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LongSlot {
    pub hash: u32,
    pub len: u32,
    pub epoch: u32,
    pub byte_off: u32,
    pub id_off: u32,
    pub n_ids: u32,
}

impl Default for LongSlot {
    fn default() -> Self {
        Self { hash: 0, len: 0, epoch: 0, byte_off: 0, id_off: 0, n_ids: 0 }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub struct LongBucket {
    pub slots: [LongSlot; 2],
    pub victim: u32,
    pub _pad: [u32; 3],
}

pub struct NeonScratch {
    pub epoch: u32,
    pub ends: [u32; 256],
    pub memo47: Vec<Memo47Bucket>,
    pub memo815: Vec<Memo815Bucket>,
    pub long_tbl: Vec<LongBucket>,
    pub arena_bytes: Vec<u8>,
    pub arena_ids: Vec<u32>,
    pub arena_bpos: usize,
    pub arena_ipos: usize,
    // Reusable solver buffers for pieces > 128 symbols
    pub sym_buf: Vec<u32>,
    #[allow(dead_code)]
    pub rank_buf: Vec<u32>,
    pub next_buf: Vec<u32>,
    pub prev_buf: Vec<u32>,
    pub heap_buf: BinaryHeap<Reverse<(u32, u32)>>,
    pub cabi_out: Vec<u32>,
}

impl NeonScratch {
    pub fn new() -> Self {
        Self {
            epoch: 1,
            ends: [0; 256],
            memo47: vec![Memo47Bucket::default(); MEMO47_BUCKETS],
            memo815: vec![Memo815Bucket::default(); MEMO815_BUCKETS],
            long_tbl: vec![LongBucket::default(); LONG_BUCKETS],
            arena_bytes: vec![0u8; 262_144],
            arena_ids: vec![0u32; 131_072],
            arena_bpos: 0,
            arena_ipos: 0,
            sym_buf: Vec::with_capacity(512),
            rank_buf: Vec::with_capacity(512),
            next_buf: Vec::with_capacity(512),
            prev_buf: Vec::with_capacity(512),
            heap_buf: BinaryHeap::with_capacity(512),
            cabi_out: Vec::new(),
        }
    }

    #[inline(always)]
    pub fn reset(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch >= (1u32 << 27) || self.epoch == 0 {
            self.epoch = 1;
            for b in &mut self.memo47 { b.meta = [0; 2]; }
            for b in &mut self.memo815 {
                b.slots[0].meta = 0;
                b.slots[1].meta = 0;
            }
            for lb in &mut self.long_tbl {
                lb.slots[0].epoch = 0;
                lb.slots[1].epoch = 0;
            }
        }
        self.arena_bpos = 0;
        self.arena_ipos = 0;
    }

    #[inline(always)]
    pub fn arena_push_ids(&mut self, ids: &[u32]) -> Option<u32> {
        let need = ids.len();
        if self.arena_ipos + need > self.arena_ids.len() {
            let new_len = (self.arena_ids.len() * 2).max(self.arena_ipos + need).min(ARENA_IDS_MAX);
            if self.arena_ipos + need > new_len {
                return None;
            }
            self.arena_ids.resize(new_len, 0);
        }
        let off = self.arena_ipos;
        unsafe {
            std::ptr::copy_nonoverlapping(ids.as_ptr(), self.arena_ids.as_mut_ptr().add(off), need);
        }
        self.arena_ipos = off + need;
        Some(off as u32)
    }

    #[inline(always)]
    pub fn arena_push_long(&mut self, bytes: &[u8], ids: &[u32]) -> Option<(u32, u32)> {
        if self.arena_bpos + bytes.len() > self.arena_bytes.len() {
            let new_len = (self.arena_bytes.len() * 2).max(self.arena_bpos + bytes.len()).min(ARENA_BYTES_MAX);
            if self.arena_bpos + bytes.len() > new_len {
                return None;
            }
            self.arena_bytes.resize(new_len, 0);
        }
        if self.arena_ipos + ids.len() > self.arena_ids.len() {
            let new_len = (self.arena_ids.len() * 2).max(self.arena_ipos + ids.len()).min(ARENA_IDS_MAX);
            if self.arena_ipos + ids.len() > new_len {
                return None;
            }
            self.arena_ids.resize(new_len, 0);
        }
        let boff = self.arena_bpos;
        let ioff = self.arena_ipos;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.arena_bytes.as_mut_ptr().add(boff), bytes.len());
            std::ptr::copy_nonoverlapping(ids.as_ptr(), self.arena_ids.as_mut_ptr().add(ioff), ids.len());
        }
        self.arena_bpos = boff + bytes.len();
        self.arena_ipos = ioff + ids.len();
        Some((boff as u32, ioff as u32))
    }
}

// ============================================================================
// NeonSolve: Exact BPE solver
// - Fast stack path for len <= 64 (99.95% of all K6 pieces!)
// - Wave 0 initializes ALL n-1 raw byte pair ranks via L2-resident exact2[u16]
//   (ZERO pair_table hash probes for the initial array!).
// - Each canonical leftmost-min merge updates ONLY the 1-2 newly adjacent pairs
//   via pair_bloom + pair_table (at most 2 lookups per merge, 100% exact).
// ============================================================================

#[inline(always)]
unsafe fn next_premerged_sym(model: &NeonModel, pp: *const u8, p: usize, n: usize) -> (u32, usize) {
    let b0 = *pp.add(p);
    if b0 >= 0xE0 && b0 <= 0xEF && p + 2 < n {
        let b1 = *pp.add(p + 1);
        let b2 = *pp.add(p + 2);
        if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
            let cp = (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
            if cp >= 0x0800 && !(0xD800..=0xDFFF).contains(&cp) {
                let pm = *model.premerge3_bmp.as_ptr().add(cp as usize);
                let id = (pm as u32) & PM3_NONE_ID;
                if id != PM3_NONE_ID {
                    let lr = (pm >> 18) as u16;
                    let left_ok = (p == 0) || ((lr & (1u16 << (*pp.add(p - 1) >> 4))) == 0);
                    let right_ok = if p + 3 == n {
                        true
                    } else {
                        let nb = *pp.add(p + 3);
                        let nib = (nb >> 4) as usize;
                        if nib == 0xE {
                            (((pm >> 34) as u16) & (1u16 << (nb & 0xF))) == 0
                        } else {
                            (((pm >> 50) as u16) & (1u16 << pm3_other_bit(nib))) == 0
                        }
                    };
                    if left_ok && right_ok {
                        return (id, 3);
                    }
                }
            }
            // Fallback to 2-byte premerge on (b0, b1) when valid continuation
            let pm2 = *model.premerge2.as_ptr().add((b0 as usize) | ((b1 as usize) << 8));
            if pm2.id != NONE_ID {
                let left_ok = (p == 0) || ((pm2.left_risk & (1u16 << (*pp.add(p - 1) >> 4))) == 0);
                let right_ok = (pm2.right_risk & (1u16 << (b2 >> 4))) == 0;
                if left_ok && right_ok {
                    return (pm2.id, 2);
                }
            }
        }
    } else if b0 >= 0xC2 && b0 <= 0xEF && p + 1 < n {
        let b1 = *pp.add(p + 1);
        if (b1 & 0xC0) == 0x80 {
            let pm = *model.premerge2.as_ptr().add((b0 as usize) | ((b1 as usize) << 8));
            if pm.id != NONE_ID {
                let left_ok = (p == 0) || ((pm.left_risk & (1u16 << (*pp.add(p - 1) >> 4))) == 0);
                let right_ok = (p + 2 == n) || ((pm.right_risk & (1u16 << (*pp.add(p + 2) >> 4))) == 0);
                if left_ok && right_ok {
                    return (pm.id, 2);
                }
            }
        }
    }
    (*model.byte2id.as_ptr().add(b0 as usize), 1)
}

#[repr(C, align(64))]
struct AlignedU32x128([u32; 128]);

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn find_min_avx512(ranks_ptr: *const u32, chunks: usize) -> (u32, usize) {
    use std::arch::x86_64::*;
    let p = ranks_ptr as *const __m512i;
    match chunks {
        1 => {
            let v0 = _mm512_load_si512(p);
            let best = _mm512_reduce_min_epu32(v0);
            if best == NONE_ID { return (NONE_ID, 0); }
            let mask = _mm512_cmpeq_epi32_mask(v0, _mm512_set1_epi32(best as i32));
            (best, mask.trailing_zeros() as usize)
        }
        2 => {
            let v0 = _mm512_load_si512(p);
            let v1 = _mm512_load_si512(p.add(1));
            let vmin = _mm512_min_epu32(v0, v1);
            let best = _mm512_reduce_min_epu32(vmin);
            if best == NONE_ID { return (NONE_ID, 0); }
            let vb = _mm512_set1_epi32(best as i32);
            let m0 = _mm512_cmpeq_epi32_mask(v0, vb);
            if m0 != 0 { return (best, m0.trailing_zeros() as usize); }
            let m1 = _mm512_cmpeq_epi32_mask(v1, vb);
            (best, 16 + m1.trailing_zeros() as usize)
        }
        3 | 4 => {
            let v0 = _mm512_load_si512(p);
            let v1 = _mm512_load_si512(p.add(1));
            let v2 = _mm512_load_si512(p.add(2));
            let mut vmin = _mm512_min_epu32(_mm512_min_epu32(v0, v1), v2);
            if chunks == 4 {
                vmin = _mm512_min_epu32(vmin, _mm512_load_si512(p.add(3)));
            }
            let best = _mm512_reduce_min_epu32(vmin);
            if best == NONE_ID { return (NONE_ID, 0); }
            let vb = _mm512_set1_epi32(best as i32);
            let m0 = _mm512_cmpeq_epi32_mask(v0, vb);
            if m0 != 0 { return (best, m0.trailing_zeros() as usize); }
            let m1 = _mm512_cmpeq_epi32_mask(v1, vb);
            if m1 != 0 { return (best, 16 + m1.trailing_zeros() as usize); }
            let m2 = _mm512_cmpeq_epi32_mask(v2, vb);
            if m2 != 0 { return (best, 32 + m2.trailing_zeros() as usize); }
            let m3 = _mm512_cmpeq_epi32_mask(_mm512_load_si512(p.add(3)), vb);
            (best, 48 + m3.trailing_zeros() as usize)
        }
        _ => {
            let mut vmin = _mm512_load_si512(p);
            for c in 1..chunks {
                vmin = _mm512_min_epu32(vmin, _mm512_load_si512(p.add(c)));
            }
            let best = _mm512_reduce_min_epu32(vmin);
            if best == NONE_ID { return (NONE_ID, 0); }
            let vb = _mm512_set1_epi32(best as i32);
            for c in 0..chunks {
                let m = _mm512_cmpeq_epi32_mask(_mm512_load_si512(p.add(c)), vb);
                if m != 0 {
                    return (best, (c << 4) + m.trailing_zeros() as usize);
                }
            }
            (NONE_ID, 0)
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f"), target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn find_min_avx2(ranks_ptr: *const u32, chunks16: usize) -> (u32, usize) {
    use std::arch::x86_64::*;
    let p = ranks_ptr as *const __m256i;
    let chunks8 = chunks16 << 1;
    let mut vmin = _mm256_load_si256(p);
    for c in 1..chunks8 {
        vmin = _mm256_min_epu32(vmin, _mm256_load_si256(p.add(c)));
    }
    let lo = _mm256_castsi256_si128(vmin);
    let hi = _mm256_extracti128_si256(vmin, 1);
    let m4 = _mm_min_epu32(lo, hi);
    let m2 = _mm_min_epu32(m4, _mm_shuffle_epi32(m4, 0b01_00_11_10));
    let m1 = _mm_min_epu32(m2, _mm_shuffle_epi32(m2, 0b10_11_00_01));
    let best = _mm_cvtsi128_si32(m1) as u32;
    if best == NONE_ID {
        return (NONE_ID, 0);
    }
    let vb = _mm256_set1_epi32(best as i32);
    for c in 0..chunks8 {
        let eq = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_load_si256(p.add(c)), vb))) as u32;
        if eq != 0 {
            return (best, (c << 3) + eq.trailing_zeros() as usize);
        }
    }
    (NONE_ID, 0)
}

#[inline(always)]
unsafe fn compact_merge_loop<const NOT_IN_VOCAB: bool>(
    model: &NeonModel,
    syms: *mut u32,
    ranks: *mut u32,
    m: usize,
    mut best: u32,
    mut best_i: usize,
    out: *mut u32,
) -> usize {
    let mut cur = m;
    while best != NONE_ID {
        #[cfg(not(neon_no_cert4))]
        let best_id = best >> 4;
        #[cfg(neon_no_cert4)]
        let best_id = best >> 2;
        // For an exact whole-piece miss, four roots require at most two merges.
        #[cfg(not(neon_no_cert4))]
        if NOT_IN_VOCAB && (3..=4).contains(&cur) {
            if cur==3 {
                *out=if best_i==0 {best_id} else {*syms};
                *out.add(1)=if best_i==0 {*syms.add(2)} else {best_id};
                return 2;
            }
            debug_assert_eq!(cur,4);
            let x=if best_i==0 {best_id} else {*syms};
            let y=match best_i {0=>*syms.add(2),1=>best_id,_=>*syms.add(1)};
            let z=if best_i==2 {best_id} else {*syms.add(3)};
            let l=if best_i==2 {*ranks} else if best_i==0 {
                if best & (if y<256 {1}else{2})!=0 {NONE_ID} else {model.lookup_pair_packed(x,y)}
            } else if best & (if x<256 {4}else{8})!=0 {NONE_ID} else {model.lookup_pair_packed(x,y)};
            let r=if best_i==0 {*ranks.add(2)} else if best_i==2 {
                if best & (if y<256 {4}else{8})!=0 {NONE_ID} else {model.lookup_pair_packed(y,z)}
            } else if best & (if z<256 {1}else{2})!=0 {NONE_ID} else {model.lookup_pair_packed(y,z)};
            if l==NONE_ID && r==NONE_ID {
                *out=x;*out.add(1)=y;*out.add(2)=z;
                return 3;
            }
            *out=if l<=r {l>>4} else {x};
            *out.add(1)=if l<=r {z} else {r>>4};
            return 2;
        }
        *syms.add(best_i) = best_id;
        let rem_syms = cur - best_i - 2;
        if rem_syms > 0 {
            std::ptr::copy(syms.add(best_i + 2), syms.add(best_i + 1), rem_syms);
            if rem_syms > 1 {
                std::ptr::copy(ranks.add(best_i + 2), ranks.add(best_i + 1), rem_syms - 1);
            }
        }
        cur -= 1;
        // Generalized W5 ClosedNeg3 Theorem:
        // When the complete closed interval I is ALREADY proven not in V (static47/static815 miss),
        // reaching cur == 2 proves (syms[0], syms[1]) cannot merge (else bytes(I) would be in V)!
        if cur == (if NOT_IN_VOCAB { 2 } else { 1 }) {
            break;
        }
        if best_i > 0 {
            let lsym = *syms.add(best_i - 1);
            #[cfg(not(neon_no_cert4))]
            let lflag = if lsym < 256 { PAIR_FLAG_NO_L_ATOM } else { PAIR_FLAG_NO_L_COMP };
            #[cfg(neon_no_cert4)]
            let lflag = PAIR_FLAG_NO_LEFT;
            *ranks.add(best_i - 1) = if (best & lflag) != 0 {
                NONE_ID
            } else {
                model.lookup_pair_packed(lsym, best_id)
            };
        }
        if best_i + 1 < cur {
            let rsym = *syms.add(best_i + 1);
            #[cfg(not(neon_no_cert4))]
            let rflag = if rsym < 256 { PAIR_FLAG_NO_R_ATOM } else { PAIR_FLAG_NO_R_COMP };
            #[cfg(neon_no_cert4)]
            let rflag = PAIR_FLAG_NO_RIGHT;
            *ranks.add(best_i) = if (best & rflag) != 0 {
                NONE_ID
            } else {
                model.lookup_pair_packed(best_id, rsym)
            };
        }
        best = *ranks;
        best_i = 0;
        for j in 1..(cur - 1) {
            let r = *ranks.add(j);
            if r < best {
                best = r;
                best_i = j;
            }
        }
    }
    std::ptr::copy_nonoverlapping(syms, out, cur);
    cur
}


// Each live root keeps the index of its first original symbol.
// The low nibble breaks ties in original order. All-ones is infinity.
#[inline(always)]
unsafe fn sparse<const MISS:bool, const N:usize>(
    model:&NeonModel, syms:*mut u32, ranks:*mut u32, m:usize,
    mut best:u32, mut i:usize, out:*mut u32
)->usize {
    assert!(N==16);
    use std::arch::x86_64::*;
    let valid8=|p:*mut u32| _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_loadu_si256(p.cast()))) as u32;
    let mut edges=!(valid8(ranks)|(valid8(ranks.add(8))<<8))&0x7fff;
    let mut live=(1u32<<m)-1;
    let mut count=m;
    while best!=NONE_ID {
        let id=best>>4;
        *syms.add(i)=id;
        let after=live & (!1u32<<i);
        let j=after.trailing_zeros() as usize;
        live &= !(1<<j);
        count-=1;
        if count==if MISS {2} else {1} {break}
        edges &= !((1<<i)|(1<<j));
        let left=live & ((1u32<<i)-1);
        if left!=0 {
            let k=(31-left.leading_zeros()) as usize;
            let a=*syms.add(k);
            let f=if a<256 {PAIR_FLAG_NO_L_ATOM} else {PAIR_FLAG_NO_L_COMP};
            *ranks.add(k)=if best&f==0 {model.lookup_pair_packed(a,id)} else {NONE_ID};
            edges=(edges&!(1<<k))|(((*ranks.add(k)!=NONE_ID) as u32)<<k);
        }
        let right=after&(after-1);
        *ranks.add(i)=if right!=0 {
            let b=*syms.add(right.trailing_zeros() as usize);
            let f=if b<256 {PAIR_FLAG_NO_R_ATOM} else {PAIR_FLAG_NO_R_COMP};
            if best&f==0 {model.lookup_pair_packed(id,b)} else {NONE_ID}
        }else{NONE_ID};
        edges|=((*ranks.add(i)!=NONE_ID) as u32)<<i;
        if edges==0 {break}
        i=edges.trailing_zeros() as usize;
        best=*ranks.add(i);
        let mut other=edges&(edges-1);
        while other!=0 {
            let k=other.trailing_zeros() as usize;
            let r=*ranks.add(k);
            if r<best {best=r;i=k}
            other&=other-1;
        }
    }
    for k in 0..count {
        *out.add(k)=*syms.add(live.trailing_zeros() as usize);
        live&=live-1;
    }
    count
}

/// Register-resident exact BPE solver for ASCII 4..=7B static+memo misses:
/// generates all adjacent 16-bit byte-pair keys `p_i = (k59 >> 8i) & 0xFFFF` independently
/// in registers so all `exact2` Wave-0 loads overlap in parallel (zero serial prev_b chain!).
#[allow(dead_code)]
#[inline(never)]
pub fn solve_tiny_4_7_ascii(model: &NeonModel, k59: u64, n: usize, out: *mut u32) -> usize {
    debug_assert!((4..=7).contains(&n));
    let mut syms = [0u32; 8];
    let mut ranks = [NONE_ID; 8];
    unsafe {
        let b2i = model.byte2id.as_ptr();
        let ex2 = model.exact2.as_ptr();
        // Independent parallel exact2 pair-key generation directly from register k59
        let r0 = *ex2.add((k59 & 0xFFFF) as usize);
        let r1 = *ex2.add(((k59 >> 8) & 0xFFFF) as usize);
        let r2 = *ex2.add(((k59 >> 16) & 0xFFFF) as usize);
        *ranks.get_unchecked_mut(0) = r0;
        *ranks.get_unchecked_mut(1) = r1;
        *ranks.get_unchecked_mut(2) = r2;
        let mut best = r0;
        let mut best_i = 0usize;
        if r1 < best { best = r1; best_i = 1; }
        if r2 < best { best = r2; best_i = 2; }
        if n > 4 {
            let r3 = *ex2.add(((k59 >> 24) & 0xFFFF) as usize);
            *ranks.get_unchecked_mut(3) = r3;
            if r3 < best { best = r3; best_i = 3; }
            if n > 5 {
                let r4 = *ex2.add(((k59 >> 32) & 0xFFFF) as usize);
                *ranks.get_unchecked_mut(4) = r4;
                if r4 < best { best = r4; best_i = 4; }
                if n > 6 {
                    let r5 = *ex2.add(((k59 >> 40) & 0xFFFF) as usize);
                    *ranks.get_unchecked_mut(5) = r5;
                    if r5 < best { best = r5; best_i = 5; }
                }
            }
        }
        // Extract atomic byte IDs directly from k59 (independent shifts)
        *syms.get_unchecked_mut(0) = *b2i.add((k59 & 0xFF) as usize);
        *syms.get_unchecked_mut(1) = *b2i.add(((k59 >> 8) & 0xFF) as usize);
        *syms.get_unchecked_mut(2) = *b2i.add(((k59 >> 16) & 0xFF) as usize);
        *syms.get_unchecked_mut(3) = *b2i.add(((k59 >> 24) & 0xFF) as usize);
        if n > 4 { *syms.get_unchecked_mut(4) = *b2i.add(((k59 >> 32) & 0xFF) as usize); }
        if n > 5 { *syms.get_unchecked_mut(5) = *b2i.add(((k59 >> 40) & 0xFF) as usize); }
        if n > 6 { *syms.get_unchecked_mut(6) = *b2i.add(((k59 >> 48) & 0xFF) as usize); }
        if best == NONE_ID {
            std::ptr::copy_nonoverlapping(syms.as_ptr(), out, n);
            return n;
        }
        compact_merge_loop::<true>(model, syms.as_mut_ptr(), ranks.as_mut_ptr(), n, best, best_i, out)
    }
}

/// Register-resident exact BPE solver for ASCII 8..=15B static+memo misses:
/// reuses the ALREADY-LOADED `(lo, hi)` register pair to generate all `n-1` adjacent
/// 16-bit byte-pair keys independently (only `p7` crosses `(lo >> 56) | ((hi & 0xFF) << 8)`),
/// eliminating all byte-by-byte memory re-reads and UTF-8 premerge checks!
#[allow(dead_code)]
#[inline(never)]
pub fn solve_tiny_8_15_ascii(model: &NeonModel, lo: u64, hi: u64, n: usize, out: *mut u32) -> usize {
    debug_assert!((8..=15).contains(&n));
    let mut syms = [0u32; 16];
    let mut ranks = [NONE_ID; 16];
    unsafe {
        let b2i = model.byte2id.as_ptr();
        let ex2 = model.exact2.as_ptr();
        // 7 independent Wave-0 exact2 lookups from `lo`
        let r0 = *ex2.add((lo & 0xFFFF) as usize);
        let r1 = *ex2.add(((lo >> 8) & 0xFFFF) as usize);
        let r2 = *ex2.add(((lo >> 16) & 0xFFFF) as usize);
        let r3 = *ex2.add(((lo >> 24) & 0xFFFF) as usize);
        let r4 = *ex2.add(((lo >> 32) & 0xFFFF) as usize);
        let r5 = *ex2.add(((lo >> 40) & 0xFFFF) as usize);
        let r6 = *ex2.add(((lo >> 48) & 0xFFFF) as usize);
        *ranks.get_unchecked_mut(0) = r0;
        *ranks.get_unchecked_mut(1) = r1;
        *ranks.get_unchecked_mut(2) = r2;
        *ranks.get_unchecked_mut(3) = r3;
        *ranks.get_unchecked_mut(4) = r4;
        *ranks.get_unchecked_mut(5) = r5;
        *ranks.get_unchecked_mut(6) = r6;
        let mut best = r0;
        let mut best_i = 0usize;
        if r1 < best { best = r1; best_i = 1; }
        if r2 < best { best = r2; best_i = 2; }
        if r3 < best { best = r3; best_i = 3; }
        if r4 < best { best = r4; best_i = 4; }
        if r5 < best { best = r5; best_i = 5; }
        if r6 < best { best = r6; best_i = 6; }
        // Cross-word boundary pair p7 + remaining pairs from `hi`
        if n > 8 {
            let r7 = *ex2.add((((lo >> 56) & 0xFF) | ((hi & 0xFF) << 8)) as usize);
            *ranks.get_unchecked_mut(7) = r7;
            if r7 < best { best = r7; best_i = 7; }
            for i in 8..(n - 1) {
                let r = *ex2.add(((hi >> ((i - 8) * 8)) & 0xFFFF) as usize);
                *ranks.get_unchecked_mut(i) = r;
                if r < best { best = r; best_i = i; }
            }
        }
        // Extract atomic byte IDs directly from `lo` and `hi`
        *syms.get_unchecked_mut(0) = *b2i.add((lo & 0xFF) as usize);
        *syms.get_unchecked_mut(1) = *b2i.add(((lo >> 8) & 0xFF) as usize);
        *syms.get_unchecked_mut(2) = *b2i.add(((lo >> 16) & 0xFF) as usize);
        *syms.get_unchecked_mut(3) = *b2i.add(((lo >> 24) & 0xFF) as usize);
        *syms.get_unchecked_mut(4) = *b2i.add(((lo >> 32) & 0xFF) as usize);
        *syms.get_unchecked_mut(5) = *b2i.add(((lo >> 40) & 0xFF) as usize);
        *syms.get_unchecked_mut(6) = *b2i.add(((lo >> 48) & 0xFF) as usize);
        *syms.get_unchecked_mut(7) = *b2i.add(((lo >> 56) & 0xFF) as usize);
        for i in 8..n {
            *syms.get_unchecked_mut(i) = *b2i.add(((hi >> ((i - 8) * 8)) & 0xFF) as usize);
        }
        if best == NONE_ID {
            std::ptr::copy_nonoverlapping(syms.as_ptr(), out, n);
            return n;
        }
        compact_merge_loop::<true>(model, syms.as_mut_ptr(), ranks.as_mut_ptr(), n, best, best_i, out)
    }
}

/// Exact stack-only BPE solver for tiny pieces (len <= 16).
/// Uses a 128-byte compact array stack frame with zero heap, zero AVX-512 state,
/// and zero linked-list setup overhead so `encode_into`'s hot loop stays tiny.
#[inline(never)]
pub fn solve_tiny_16(model: &NeonModel, piece: &[u8], out: *mut u32) -> usize {
    let n = piece.len();
    debug_assert!(n >= 2 && n <= 16);

    let mut syms = [0u32; 16];
    let mut ranks = [NONE_ID; 16];

    let mut any_hi = 0u8;
    for &b in piece {
        any_hi |= b;
    }

    let m: usize;
    let mut best = NONE_ID;
    let mut best_i = 0usize;
    let all_cjk = false;

    if (any_hi & 0x80) == 0 {
        unsafe {
            let b2i = model.byte2id.as_ptr();
            let ex2 = model.exact2.as_ptr();
            let pp = piece.as_ptr();
            let mut prev_b = *pp as usize;
            *syms.get_unchecked_mut(0) = *b2i.add(prev_b);
            for i in 0..(n - 1) {
                let cur_b = *pp.add(i + 1) as usize;
                *syms.get_unchecked_mut(i + 1) = *b2i.add(cur_b);
                let r = *ex2.add(prev_b | (cur_b << 8));
                *ranks.get_unchecked_mut(i) = r;
                if r < best {
                    best = r;
                    best_i = i;
                }
                prev_b = cur_b;
            }
            if best == NONE_ID {
                std::ptr::copy_nonoverlapping(syms.as_ptr(), out, n);
                return n;
            }
        }
        m = n;
    } else {
        m = unsafe {
            let mut cnt = 0usize;
            let mut p = 0usize;
            let pp = piece.as_ptr();
            while p < n {
                let (sym, step) = next_premerged_sym(model, pp, p, n);
                *syms.get_unchecked_mut(cnt) = sym;
                cnt += 1;
                p += step;
            }
            if cnt == 1 {
                *out = *syms.get_unchecked(0);
                return 1;
            }
            for j in 0..(cnt - 1) {
                let r = model.lookup_pair_packed(*syms.get_unchecked(j), *syms.get_unchecked(j + 1));
                *ranks.get_unchecked_mut(j) = r;
                if r < best {
                    best = r;
                    best_i = j;
                }
            }
            if best == NONE_ID {
                std::ptr::copy_nonoverlapping(syms.as_ptr(), out, cnt);
                return cnt;
            }
            cnt
        };
    }

    let _ = all_cjk;
    if any_hi & 128 == 0 { unsafe { compact_merge_loop::<false>(model, syms.as_mut_ptr(), ranks.as_mut_ptr(), m, best, best_i, out) } } else { unsafe { sparse::<false,16>(model, syms.as_mut_ptr(), ranks.as_mut_ptr(), m, best, best_i, out) } }
}

/// Exact stack-only BPE solver for tiny pieces (len <= 16) ALREADY proven not in V (`I ∉ V`).
/// Applies generalized W5 ClosedNeg3 termination at `cur == 2`.
#[inline(never)]
pub fn solve_tiny_16_miss(model: &NeonModel, piece: &[u8], out: *mut u32) -> usize {
    let n = piece.len();
    debug_assert!(n >= 2 && n <= 16);

    let mut syms = [0u32; 16];
    let mut ranks = [NONE_ID; 16];

    let mut any_hi = 0u8;
    for &b in piece {
        any_hi |= b;
    }

    let m: usize;
    let mut best = NONE_ID;
    let mut best_i = 0usize;

    if (any_hi & 0x80) == 0 {
        unsafe {
            let b2i = model.byte2id.as_ptr();
            let ex2 = model.exact2.as_ptr();
            let pp = piece.as_ptr();
            let mut prev_b = *pp as usize;
            *syms.get_unchecked_mut(0) = *b2i.add(prev_b);
            for i in 0..(n - 1) {
                let cur_b = *pp.add(i + 1) as usize;
                *syms.get_unchecked_mut(i + 1) = *b2i.add(cur_b);
                let r = *ex2.add(prev_b | (cur_b << 8));
                *ranks.get_unchecked_mut(i) = r;
                if r < best {
                    best = r;
                    best_i = i;
                }
                prev_b = cur_b;
            }
            if best == NONE_ID {
                std::ptr::copy_nonoverlapping(syms.as_ptr(), out, n);
                return n;
            }
        }
        m = n;
    } else {
        if n>=6 && piece[0].is_ascii()==(n%2==1) && piece[n%2]&0xfe==0xd0 {
            if let Some(ru)=&model.ru {
                if let Some(k)=unsafe{ru_initial(model,ru,piece,out)} {return k}
            }
        }
        m = unsafe {
            let mut cnt = 0usize;
            let mut p = 0usize;
            let pp = piece.as_ptr();
            while p < n {
                let (sym, step) = next_premerged_sym(model, pp, p, n);
                *syms.get_unchecked_mut(cnt) = sym;
                cnt += 1;
                p += step;
            }
            if cnt <= 2 {
                // Proven I ∉ V: 1 or 2 active roots covering closed I cannot merge!
                std::ptr::copy_nonoverlapping(syms.as_ptr(), out, cnt);
                return cnt;
            }
            for j in 0..(cnt - 1) {
                let r = model.lookup_pair_packed(*syms.get_unchecked(j), *syms.get_unchecked(j + 1));
                *ranks.get_unchecked_mut(j) = r;
                if r < best {
                    best = r;
                    best_i = j;
                }
            }
            if best == NONE_ID {
                std::ptr::copy_nonoverlapping(syms.as_ptr(), out, cnt);
                return cnt;
            }
            cnt
        };
    }

    if any_hi & 128 == 0 { unsafe { compact_merge_loop::<true>(model, syms.as_mut_ptr(), ranks.as_mut_ptr(), m, best, best_i, out) } } else { unsafe { sparse::<true,16>(model, syms.as_mut_ptr(), ranks.as_mut_ptr(), m, best, best_i, out) } }
}

#[inline(always)]
unsafe fn medium_linked_loop<const CJK: bool>(
    model: &NeonModel,
    syms_ptr: *mut u32,
    ranks_ptr: *mut u32,
    next_ptr: *mut u8,
    prev_ptr: *mut u8,
    m: usize,
    mut best: u32,
    mut best_i: usize,
    out: *mut u32,
) -> usize {
    let chunks = (m + 15) >> 4;
    for k in (m - 1)..(chunks * 16) {
        *ranks_ptr.add(k) = NONE_ID;
    }
    for j in 0..m {
        *prev_ptr.add(j) = if j == 0 { 0xFF } else { (j - 1) as u8 };
        *next_ptr.add(j) = if j + 1 == m { 0xFF } else { (j + 1) as u8 };
    }
    let mut active = m;

    while best != NONE_ID {
        #[cfg(not(neon_no_cert4))]
        let best_id = best >> 4;
        #[cfg(neon_no_cert4)]
        let best_id = best >> 2;
        let nxt = *next_ptr.add(best_i) as usize;
        *syms_ptr.add(best_i) = best_id;
        *ranks_ptr.add(nxt) = NONE_ID;

        let nn = *next_ptr.add(nxt);
        *next_ptr.add(best_i) = nn;
        if nn != 0xFF {
            *prev_ptr.add(nn as usize) = best_i as u8;
            let rsym = *syms_ptr.add(nn as usize);
            #[cfg(not(neon_no_cert4))]
            let rflag = if rsym < 256 { PAIR_FLAG_NO_R_ATOM } else { PAIR_FLAG_NO_R_COMP };
            #[cfg(neon_no_cert4)]
            let rflag = PAIR_FLAG_NO_RIGHT;
            *ranks_ptr.add(best_i) = if (best & rflag) != 0 {
                NONE_ID
            } else {
                model.lookup_pair_packed(best_id, rsym)
            };
        } else {
            *ranks_ptr.add(best_i) = NONE_ID;
        }

        let prv = *prev_ptr.add(best_i);
        if prv != 0xFF {
            let lsym = *syms_ptr.add(prv as usize);
            #[cfg(not(neon_no_cert4))]
            let lflag = if lsym < 256 { PAIR_FLAG_NO_L_ATOM } else { PAIR_FLAG_NO_L_COMP };
            #[cfg(neon_no_cert4)]
            let lflag = PAIR_FLAG_NO_LEFT;
            *ranks_ptr.add(prv as usize) = if (best & lflag) != 0 {
                NONE_ID
            } else {
                model.lookup_pair_packed(lsym, best_id)
            };
        }

        active -= 1;
        if active < 2 {
            break;
        }

        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        {
            let (nb, ni) = find_min_avx512(ranks_ptr, chunks);
            best = nb;
            best_i = ni;
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f"), target_feature = "avx2"))]
        {
            let (nb, ni) = find_min_avx2(ranks_ptr, chunks);
            best = nb;
            best_i = ni;
        }
        #[cfg(not(all(target_arch = "x86_64", any(target_feature = "avx512f", target_feature = "avx2"))))]
        {
            best = NONE_ID;
            best_i = 0;
            for j in 0..(m - 1) {
                let r = *ranks_ptr.add(j);
                if r < best {
                    best = r;
                    best_i = j;
                }
            }
        }
    }

    let mut out_n = 0usize;
    let mut cur = 0u8;
    while cur != 0xFF {
        let idx = cur as usize;
        *out.add(out_n) = *syms_ptr.add(idx);
        out_n += 1;
        cur = *next_ptr.add(idx);
    }
    out_n
}

#[inline(never)]
pub fn solve_medium_128(model: &NeonModel, piece: &[u8], out: *mut u32) -> Option<usize> {
    let n = piece.len();
    debug_assert!(n >= 2 && n <= 256);

    if n>16 && n<=128 && piece[0].is_ascii()==(n%2==1) && piece[n%2]&0xfe==0xd0 {
        if let Some(ru)=&model.ru{
            if let Some(k)=unsafe{ru_initial(model,ru,piece,out)} {return Some(k)}
        }
    }
    let mut syms_u = std::mem::MaybeUninit::<[u32; 128]>::uninit();
    let mut ranks_u = std::mem::MaybeUninit::<AlignedU32x128>::uninit();
    let mut next_u = std::mem::MaybeUninit::<[u8; 128]>::uninit();
    let mut prev_u = std::mem::MaybeUninit::<[u8; 128]>::uninit();

    let syms_ptr = syms_u.as_mut_ptr() as *mut u32;
    let ranks_ptr = ranks_u.as_mut_ptr() as *mut u32;
    let next_ptr = next_u.as_mut_ptr() as *mut u8;
    let prev_ptr = prev_u.as_mut_ptr() as *mut u8;

    let mut any_hi = 0u8;
    for &b in piece {
        any_hi |= b;
    }

    let m: usize;
    let mut best = NONE_ID;
    let mut best_i = 0usize;
    let all_cjk = false;

    if (any_hi & 0x80) == 0 {
        if n > 128 {
            return None;
        }
        unsafe {
            let b2i = model.byte2id.as_ptr();
            let ex2 = model.exact2.as_ptr();
            let pp = piece.as_ptr();
            let mut prev_b = *pp as usize;
            *syms_ptr = *b2i.add(prev_b);
            for i in 0..(n - 1) {
                let cur_b = *pp.add(i + 1) as usize;
                *syms_ptr.add(i + 1) = *b2i.add(cur_b);
                let r = *ex2.add(prev_b | (cur_b << 8));
                *ranks_ptr.add(i) = r;
                if r < best {
                    best = r;
                    best_i = i;
                }
                prev_b = cur_b;
            }
            if best == NONE_ID {
                std::ptr::copy_nonoverlapping(syms_ptr, out, n);
                return Some(n);
            }
        }
        m = n;
    } else {
        m = unsafe {
            let mut cnt = 0usize;
            let mut p = 0usize;
            let pp = piece.as_ptr();
            while p < n {
                if cnt == 128 {
                    return None;
                }
                let (sym, step) = next_premerged_sym(model, pp, p, n);
                *syms_ptr.add(cnt) = sym;
                cnt += 1;
                p += step;
            }
            if cnt == 1 {
                *out = *syms_ptr;
                return Some(1);
            }
            for j in 0..(cnt - 1) {
                let r = model.lookup_pair_packed(*syms_ptr.add(j), *syms_ptr.add(j + 1));
                *ranks_ptr.add(j) = r;
                if r < best {
                    best = r;
                    best_i = j;
                }
            }
            if best == NONE_ID {
                std::ptr::copy_nonoverlapping(syms_ptr, out, cnt);
                return Some(cnt);
            }
            cnt
        };
    }

    let _ = all_cjk;
    // Fast path: if premerging collapsed the piece to <= 16 symbols (typical for 30-48B CJK!),
    // solve via tiny compact array with zero linked-list setup or AVX-512 transitions.
    if m <= 16 {
        return Some(unsafe {
            compact_merge_loop::<false>(model, syms_ptr, ranks_ptr, m, best, best_i, out)
        });
    }

    Some(unsafe {
        medium_linked_loop::<false>(model, syms_ptr, ranks_ptr, next_ptr, prev_ptr, m, best, best_i, out)
    })
}

#[inline(always)]
fn long_heap_loop<const CJK: bool>(model: &NeonModel, scratch: &mut NeonScratch, m: usize) {
    if m >= 2 {
        for i in 0..(m - 1) {
            let a = scratch.sym_buf[i];
            let b = scratch.sym_buf[i + 1];
            let r = if CJK { model.lookup_pair(a, b) } else { model.lookup_pair(a, b) };
            if r != NONE_ID {
                scratch.heap_buf.push(Reverse((r, i as u32)));
            }
        }
    }

    while let Some(Reverse((rank, pos_u32))) = scratch.heap_buf.pop() {
        let pos = pos_u32 as usize;
        if scratch.sym_buf[pos] == NONE_ID {
            continue;
        }
        let nxt = scratch.next_buf[pos];
        if nxt == u32::MAX {
            continue;
        }
        let nxt_idx = nxt as usize;
        let a = scratch.sym_buf[pos];
        let b = scratch.sym_buf[nxt_idx];
        let cur_r = if CJK { model.lookup_pair(a, b) } else { model.lookup_pair(a, b) };
        if cur_r != rank {
            continue;
        }
        scratch.sym_buf[pos] = rank;
        scratch.sym_buf[nxt_idx] = NONE_ID;
        let nn = scratch.next_buf[nxt_idx];
        scratch.next_buf[pos] = nn;
        if nn != u32::MAX {
            scratch.prev_buf[nn as usize] = pos as u32;
            let nb = scratch.sym_buf[nn as usize];
            let nr = if CJK { model.lookup_pair(rank, nb) } else { model.lookup_pair(rank, nb) };
            if nr != NONE_ID {
                scratch.heap_buf.push(Reverse((nr, pos as u32)));
            }
        }
        let prv = scratch.prev_buf[pos];
        if prv != u32::MAX {
            let pa = scratch.sym_buf[prv as usize];
            let pr = if CJK { model.lookup_pair(pa, rank) } else { model.lookup_pair(pa, rank) };
            if pr != NONE_ID {
                scratch.heap_buf.push(Reverse((pr, prv)));
            }
        }
    }
}

// General exact solver for pieces exceeding 128 symbols (reusable heap + linked list, O(n log n))
pub fn solve_long_general(model: &NeonModel, piece: &[u8], scratch: &mut NeonScratch, out: &mut Vec<u32>) -> usize {
    let n = piece.len();
    if n <= 256 {
        let old = out.len();
        out.reserve(n);
        if let Some(cnt) = unsafe { solve_medium_128(model, piece, out.as_mut_ptr().add(old)) } {
            unsafe { out.set_len(old + cnt); }
            return cnt;
        }
    }

    scratch.sym_buf.clear();
    scratch.next_buf.clear();
    scratch.prev_buf.clear();
    scratch.heap_buf.clear();
    scratch.sym_buf.reserve(n);
    scratch.next_buf.reserve(n);
    scratch.prev_buf.reserve(n);

    let mut p = 0usize;
    let pp = piece.as_ptr();
    let mut all_cjk = true;
    while p < n {
        let b0 = unsafe { *pp.add(p) };
        let (sym, step) = unsafe { next_premerged_sym(model, pp, p, n) };
        if step != 3 || b0 < 0xE0 || b0 > 0xEF {
            all_cjk = false;
        }
        scratch.sym_buf.push(sym);
        p += step;
    }

    let m = scratch.sym_buf.len();
    for i in 0..m {
        scratch.prev_buf.push(if i == 0 { u32::MAX } else { (i - 1) as u32 });
        scratch.next_buf.push(if i + 1 == m { u32::MAX } else { (i + 1) as u32 });
    }

    if all_cjk {
        long_heap_loop::<true>(model, scratch, m);
    } else {
        long_heap_loop::<false>(model, scratch, m);
    }

    let old = out.len();
    let mut cur = 0u32;
    while cur != u32::MAX {
        let idx = cur as usize;
        out.push(scratch.sym_buf[idx]);
        cur = scratch.next_buf[idx];
    }
    out.len() - old
}

#[inline(always)]
pub fn hash_long(piece: &[u8]) -> u32 {
    let n = piece.len();
    let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ (n as u64);
    let mut i = 0usize;
    unsafe {
        let p = piece.as_ptr();
        while i + 8 <= n {
            let w = (p.add(i) as *const u64).read_unaligned();
            h = crc32_u64(h, w);
            i += 8;
        }
        if i < n {
            let mut tail = 0u64;
            for j in 0..(n - i) {
                tail |= (*p.add(i + j) as u64) << (j * 8);
            }
            h = crc32_u64(h, tail);
        }
    }
    h as u32
}

#[cfg(trace)] pub static mut ST:[usize;4]=[0;4];
// Domain: optional one ASCII byte followed entirely by U+0400..U+047f.
#[inline(never)]
unsafe fn ru_initial(m:&NeonModel,r:&crate::model::Ru,p:&[u8],out:*mut u32)->Option<usize>{
 let n=p.len();let start=n&1;
 let mut syms=std::mem::MaybeUninit::<[u32;128]>::uninit();
 let mut ranks=std::mem::MaybeUninit::<AlignedU32x128>::uninit();
 let a=syms.as_mut_ptr() as *mut u32;let b=ranks.as_mut_ptr() as *mut u32;
 let mut len=0usize;let mut row=0usize;let mut best=NONE_ID;let mut win=0;
 macro_rules! emit{($id:expr,$rc:expr)=>{{
 let (next,col)=$rc;let id=$id;
 if len!=0{
 let v=r.data[row*r.width+col];
 #[cfg(trace)] assert_eq!(v>>4,m.lookup_pair_packed(*a.add(len-1),id)>>4);
 *b.add(len-1)=v;if v<best {best=v;win=len-1;}
 }
 *a.add(len)=id;row=next;len+=1;
 }}}
 macro_rules! atom{($x:expr)=>{{let t=$x as usize;emit!(m.byte2id[t],r.atoms[t]);}}}
 if start==1 {atom!(p[0]);}
 let mut i=start;
 while i<n {
 let x=p[i];let y=p[i+1];
 if x&254!=208 || y&192!=128{return None}
 let t=r.chars[((x&1)*64+(y&63))as usize];
 if t.id!=NONE_ID && (i==0 || t.left_risk&(1<<(p[i-1]>>4))==0) && (i+2==n || t.right_risk&(1<<13)==0){
 emit!(t.id&262143,(((t.id>>18)&127)as usize,(t.id>>25)as usize));
 }else{atom!(x);atom!(y);}
 i+=2;
 }
 #[cfg(trace)] {
 let mut k=0;for j in 0..len{let (id,step)=next_premerged_sym(m,p.as_ptr(),k,n);assert_eq!(id,*a.add(j));k+=step;}assert_eq!(k,n);
 ST[0]+=1;ST[1]+=len-1;ST[2]+=n;ST[3]+=(best==NONE_ID)as usize;
 }
 if best==NONE_ID{std::ptr::copy_nonoverlapping(a,out,len);return Some(len)}
 if len<=16{for j in len-1..16{*b.add(j)=NONE_ID;}return Some(ru_sparse::<false,16>(m,a,b,len,best,win,out))}
 let mut nx=[0;128];let mut pr=[0;128];
 Some(ru_linked::<false>(m,a,b,nx.as_mut_ptr(),pr.as_mut_ptr(),len,best,win,out))
}

unsafe fn ru_sparse<const MISS:bool, const N:usize>(
    model:&NeonModel, syms:*mut u32, ranks:*mut u32, m:usize,
    mut best:u32, mut i:usize, out:*mut u32
)->usize {
    assert!(N==16);
    use std::arch::x86_64::*;
    let valid8=|p:*mut u32| _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_loadu_si256(p.cast()))) as u32;
    let mut edges=!(valid8(ranks)|(valid8(ranks.add(8))<<8))&0x7fff;
    let mut live=(1u32<<m)-1;
    let mut count=m;
    while best!=NONE_ID {
        let id=best>>4;
        *syms.add(i)=id;
        let after=live & (!1u32<<i);
        let j=after.trailing_zeros() as usize;
        live &= !(1<<j);
        count-=1;
        if count==if MISS {2} else {1} {break}
        edges &= !((1<<i)|(1<<j));
        let left=live & ((1u32<<i)-1);
        if left!=0 {
            let k=(31-left.leading_zeros()) as usize;
            let a=*syms.add(k);
            let f=if a<256 {PAIR_FLAG_NO_L_ATOM} else {PAIR_FLAG_NO_L_COMP};
            *ranks.add(k)=if best&f==0 {refresh(model,a,id)} else {NONE_ID};
            edges=(edges&!(1<<k))|(((*ranks.add(k)!=NONE_ID) as u32)<<k);
        }
        let right=after&(after-1);
        *ranks.add(i)=if right!=0 {
            let b=*syms.add(right.trailing_zeros() as usize);
            let f=if b<256 {PAIR_FLAG_NO_R_ATOM} else {PAIR_FLAG_NO_R_COMP};
            if best&f==0 {refresh(model,id,b)} else {NONE_ID}
        }else{NONE_ID};
        edges|=((*ranks.add(i)!=NONE_ID) as u32)<<i;
        if edges==0 {break}
        i=edges.trailing_zeros() as usize;
        best=*ranks.add(i);
        let mut other=edges&(edges-1);
        while other!=0 {
            let k=other.trailing_zeros() as usize;
            let r=*ranks.add(k);
            if r<best {best=r;i=k}
            other&=other-1;
        }
    }
    for k in 0..count {
        *out.add(k)=*syms.add(live.trailing_zeros() as usize);
        live&=live-1;
    }
    count
}
unsafe fn ru_linked<const CJK: bool>(
    model: &NeonModel,
    syms_ptr: *mut u32,
    ranks_ptr: *mut u32,
    next_ptr: *mut u8,
    prev_ptr: *mut u8,
    m: usize,
    mut best: u32,
    mut best_i: usize,
    out: *mut u32,
) -> usize {
    let chunks = (m + 15) >> 4;
    for k in (m - 1)..(chunks * 16) {
        *ranks_ptr.add(k) = NONE_ID;
    }
    for j in 0..m {
        *prev_ptr.add(j) = if j == 0 { 0xFF } else { (j - 1) as u8 };
        *next_ptr.add(j) = if j + 1 == m { 0xFF } else { (j + 1) as u8 };
    }
    let mut active = m;

    while best != NONE_ID {
        #[cfg(not(neon_no_cert4))]
        let best_id = best >> 4;
        #[cfg(neon_no_cert4)]
        let best_id = best >> 2;
        let nxt = *next_ptr.add(best_i) as usize;
        *syms_ptr.add(best_i) = best_id;
        *ranks_ptr.add(nxt) = NONE_ID;

        let nn = *next_ptr.add(nxt);
        *next_ptr.add(best_i) = nn;
        if nn != 0xFF {
            *prev_ptr.add(nn as usize) = best_i as u8;
            let rsym = *syms_ptr.add(nn as usize);
            #[cfg(not(neon_no_cert4))]
            let rflag = if rsym < 256 { PAIR_FLAG_NO_R_ATOM } else { PAIR_FLAG_NO_R_COMP };
            #[cfg(neon_no_cert4)]
            let rflag = PAIR_FLAG_NO_RIGHT;
            *ranks_ptr.add(best_i) = if (best & rflag) != 0 {
                NONE_ID
            } else {
                refresh(model,best_id, rsym)
            };
        } else {
            *ranks_ptr.add(best_i) = NONE_ID;
        }

        let prv = *prev_ptr.add(best_i);
        if prv != 0xFF {
            let lsym = *syms_ptr.add(prv as usize);
            #[cfg(not(neon_no_cert4))]
            let lflag = if lsym < 256 { PAIR_FLAG_NO_L_ATOM } else { PAIR_FLAG_NO_L_COMP };
            #[cfg(neon_no_cert4)]
            let lflag = PAIR_FLAG_NO_LEFT;
            *ranks_ptr.add(prv as usize) = if (best & lflag) != 0 {
                NONE_ID
            } else {
                refresh(model,lsym, best_id)
            };
        }

        active -= 1;
        if active < 2 {
            break;
        }

        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        {
            let (nb, ni) = find_min_avx512(ranks_ptr, chunks);
            best = nb;
            best_i = ni;
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f"), target_feature = "avx2"))]
        {
            let (nb, ni) = find_min_avx2(ranks_ptr, chunks);
            best = nb;
            best_i = ni;
        }
        #[cfg(not(all(target_arch = "x86_64", any(target_feature = "avx512f", target_feature = "avx2"))))]
        {
            best = NONE_ID;
            best_i = 0;
            for j in 0..(m - 1) {
                let r = *ranks_ptr.add(j);
                if r < best {
                    best = r;
                    best_i = j;
                }
            }
        }
    }

    let mut out_n = 0usize;
    let mut cur = 0u8;
    while cur != 0xFF {
        let idx = cur as usize;
        *out.add(out_n) = *syms_ptr.add(idx);
        out_n += 1;
        cur = *next_ptr.add(idx);
    }
    out_n
}
#[cfg(trace)]pub static mut RE:[usize;2]=[0;2];
#[inline(always)]
fn refresh(m:&NeonModel,a:u32,b:u32)->u32{
 let v=m.ru.as_ref().unwrap().get(a,b);
 #[cfg(trace)]unsafe{assert_eq!(v>>4,m.lookup_pair_packed(a,b)>>4);RE[(v!=NONE_ID)as usize]+=1;}
 v
}
