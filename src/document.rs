use std::collections::VecDeque;
use crate::{PairaxTokenizer,PairaxScratch};

struct Document {
    hot: bool,
    tag: [u64;3],
    bytes: Box<[u8]>,
    ids: Box<[u32]>,
}

impl Document {
    fn cost(&self) -> usize { self.bytes.len()+4*self.ids.len() }
}

/// Per-client cache for trusted repeated documents. Retains plaintext until
/// eviction or clear. Budget counts payload bytes, with at most 256 entries.
pub struct DocumentCache {
    model: PairaxTokenizer,
    scratch: PairaxScratch,
    entries: VecDeque<Document>,
    limit: usize,
    used: usize,
    hits: usize,
    admissions: usize,
    history: Option<Box<[u64; 256]>>,
    next: usize,
}

impl DocumentCache {
    pub fn new(model: &PairaxTokenizer, payload_bytes: usize) -> Self {
        Self { model: model.clone(), scratch: model.new_scratch(), entries: VecDeque::new(),
            limit: payload_bytes, used: 0, hits: 0, admissions: 0, history: None, next: 0 }
    }

    /// Require a recent fingerprint match before allocating a document.
    /// A collision can only change admission. Hits still require byte equality.
    pub fn deferred(model: &PairaxTokenizer, payload_bytes: usize) -> Self {
        let mut cache = Self::new(model, payload_bytes);
        cache.history = Some(Box::new([0; 256]));
        cache
    }

    pub fn admissions(&self) -> usize { self.admissions }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used = 0;
        self.hits = 0;
        self.admissions = 0;
        self.next = 0;
        if let Some(h) = &mut self.history { h.fill(0); }
        self.scratch.reset();
    }

    pub fn hits(&self) -> usize { self.hits }
    pub fn payload_bytes(&self) -> usize { self.used }

    pub fn encode(&mut self, x: &[u8], out: &mut Vec<u32>) -> usize {
        let n = x.len();
        if n < 64 || n > self.limit {
            return self.model.encode_warm(x, out, &mut self.scratch);
        }
        let word = |i:usize| u64::from_ne_bytes(x[i..i+8].try_into().unwrap());
        let tag = [word(0),word(n/2),word(n-8)];
        // Samples only reject candidates. Always compare all bytes before use.
        if let Some(doc) = self.entries.iter_mut().find(|d| d.bytes.len()==n && d.tag==tag && same(&d.bytes,x)) {
            doc.hot = true;
            out.clear();
            out.extend_from_slice(&doc.ids);
            self.hits += 1;
            return out.len();
        }
        let count = self.model.encode_warm(x, out, &mut self.scratch);
        let cost = n.saturating_add(count.saturating_mul(4));
        if cost <= self.limit {
            if let Some(h) = &mut self.history {
                let key = fingerprint(x);
                if !h.contains(&key) {
                    h[self.next] = key;
                    self.next = (self.next + 1) % h.len();
                    return count;
                }
            }
            self.admissions += 1;
            while self.entries.len() >= 256 || self.used > self.limit - cost {
                let mut first = self.entries.pop_front().unwrap();
                if first.hot {
                    first.hot = false;
                    self.entries.push_back(first);
                } else {
                    self.used -= first.cost();
                }
            }
            self.entries.push_back(Document { hot:false, tag, bytes:x.into(), ids:out.as_slice().into() });
            self.used += cost;
        }
        count
    }
}


#[inline]
fn same(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() { return false; }
    #[cfg(not(all(target_arch="x86_64", target_feature="avx2")))]
    let i = 0;
    #[cfg(all(target_arch="x86_64", target_feature="avx2"))]
    let mut i = 0;
    #[cfg(all(target_arch="x86_64", target_feature="avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        while a.len() - i >= 128 {
            let diff = |j: usize| _mm256_xor_si256(
                _mm256_loadu_si256(a.as_ptr().add(j).cast()),
                _mm256_loadu_si256(b.as_ptr().add(j).cast()));
            let x = _mm256_or_si256(diff(i),diff(i+32));
            let y = _mm256_or_si256(diff(i+64),diff(i+96));
            let z = _mm256_or_si256(x,y);
            if _mm256_testz_si256(z,z)==0 {return false;}
            i+=128;
        }
    }
    a[i..]==b[i..]
}

#[test]
fn compare_every_position() {
    for len in [64,127,128,129,255,256,257,2049,4096] {
        let a=vec![1u8;len];
        let mut b=a.clone();
        assert!(same(&a,&b));
        for i in 0..len {
            b[i]=0;
            assert!(!same(&a,&b));
            b[i]=1;
        }
    }
}

// A routing hint only. Fold full words, including interior edits, then mix
// the remaining bytes. Zero is reserved for empty history slots.
fn fingerprint(x: &[u8]) -> u64 {
    let mut acc = x.len() as u64;
    #[cfg(all(target_arch="x86_64", target_feature="avx2"))]
    let x = unsafe {
        use std::arch::x86_64::*;
        let mut a = _mm256_setzero_si256();
        let mut b = a;
        let mut c = a;
        let mut d = a;
        let mut i = 0;
        while x.len()-i >= 128 {
            let step = |v, j: usize| {
                let next = _mm256_loadu_si256(x.as_ptr().add(i+j).cast());
                _mm256_xor_si256(_mm256_add_epi64(v,next), _mm256_srli_epi64(v, 17))
            };
            a=step(a,0);
            b=step(b,32);
            c=step(c,64);
            d=step(d,96);
            i+=128;
        }
        let mut words = [0u64;4];
        for v in [a,b,c,d] {
            _mm256_storeu_si256(words.as_mut_ptr().cast(),v);
            for w in words { acc=acc.wrapping_mul(0x9e3779b185ebca87)^w; }
        }
        &x[i..]
    };
    let mut blocks = x.chunks_exact(32);
    let mut lanes = [0u64; 4];
    for b in &mut blocks {
        for (lane, w) in lanes.iter_mut().zip(b.chunks_exact(8)) {
            *lane = lane.rotate_left(7) ^ u64::from_le_bytes(w.try_into().unwrap());
        }
    }
    for v in lanes {
        acc = acc.wrapping_mul(0x9e3779b185ebca87) ^ v;
    }
    for &v in blocks.remainder() {
        acc = acc.wrapping_mul(257) ^ u64::from(v);
    }
    acc.max(1)
}
