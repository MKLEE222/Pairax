use crate::{PairaxScratch, PairaxTokenizer};
use std::sync::mpsc::{channel, Sender, Receiver};
use std::thread::{self, JoinHandle};

#[derive(Default)]
struct Block {
    input: Vec<u8>,
    cuts: Vec<usize>,
    ids: Vec<u32>,
    ends: Vec<usize>,
}

struct Worker {
    tx: Sender<Block>,
    rx: Receiver<Block>,
    handle: JoinHandle<()>,
    block: Block,
}

/// One caller lane and up to workers-1 background threads. Each owns a workspace.
/// Every nonempty document starts with a fresh memo epoch.
pub struct PairaxPool {
    model: PairaxTokenizer,
    local: PairaxScratch,
    tmp: Vec<u32>,
    threads: Vec<Worker>,
    interrupted: bool,
}

impl PairaxTokenizer {
    pub fn pool(&self, workers: usize) -> Result<PairaxPool, String> {
        if !(1..=64).contains(&workers) {
            return Err("expected 1 to 64 workers".into());
        }
        let mut pool = PairaxPool {
            model: self.clone(), local: self.new_scratch(), tmp: Vec::new(), threads: Vec::new(), interrupted: false,
        };
        for _ in 1..workers.min(thread::available_parallelism().map_or(1, usize::from)) {
            let model = self.clone();
            let (tx, jobs) = channel::<Block>();
            let (results, rx) = channel();
            let handle = thread::Builder::new().spawn(move || {
                let mut scratch = model.new_scratch();
                let mut tmp = Vec::new();
                if results.send(Block::default()).is_err() { return; }
                while let Ok(mut b) = jobs.recv() {
                    b.ids.clear();
                    b.ends.clear();
                    for p in b.cuts.windows(2) {
                        if p[0] != p[1] {
                            model.encode_reset(&b.input[p[0]..p[1]], &mut tmp, &mut scratch);
                            b.ids.extend_from_slice(&tmp);
                        }
                        b.ends.push(b.ids.len());
                    }
                    if results.send(b).is_err() { break; }
                }
            }).map_err(|e| e.to_string())?;
            let block = rx.recv().map_err(|_| "pool initialization failed")?;
            pool.threads.push(Worker { tx, rx, handle, block });
        }
        Ok(pool)
    }
}

impl Drop for PairaxPool {
    fn drop(&mut self) {
        for worker in self.threads.drain(..) {
            drop(worker.tx);
            let _ = worker.handle.join();
        }
    }
}

impl PairaxPool {
    pub fn workers(&self) -> usize { self.threads.len() + 1 }

    /// cuts contains input byte boundaries, offsets receives token boundaries.
    pub fn encode_batch_into(&mut self, bytes: &[u8], cuts: &[usize],
                             ids: &mut [u32], offsets: &mut [usize]) -> Result<usize, String> {
        if cuts.first() != Some(&0) || cuts.last() != Some(&bytes.len())
            || cuts.windows(2).any(|p| p[0] > p[1])
            || offsets.len() != cuts.len() || ids.len() < bytes.len() {
            return Err("invalid batch offsets or capacity".into());
        }
        // A failed dispatch may leave replies in flight. Never consume them
        // as a subsequent batch, even after a caller catches an unwind.
        if self.interrupted { return Err("interrupted pool; create a new pool".into()); }
        self.interrupted = true;
        let n = cuts.len()-1;
        // Avoid waking a thread for very small jobs.
        let lanes = self.workers().min(n).min(bytes.len().div_ceil(65536));
        let mut end = n;
        let mut active = 0;
        for i in (1..lanes).rev() {
            let target = (bytes.len() as u128 * i as u128 / lanes as u128) as usize;
            let start = cuts.partition_point(|&x| x < target);
            if start >= end || cuts[start] == cuts[end] { continue; }
            let worker = &mut self.threads[active];
            let mut b = std::mem::take(&mut worker.block);
            b.input.clear();
            b.input.extend_from_slice(&bytes[cuts[start]..cuts[end]]);
            b.cuts.clear();
            b.cuts.extend(cuts[start..=end].iter().map(|v| v-cuts[start]));
            worker.tx.send(b).map_err(|_| "pool worker unavailable")?;
            active += 1;
            end = start;
        }
        let mut used = 0;
        offsets[0] = 0;
        for k in 0..end {
            if cuts[k] != cuts[k+1] {
                self.model.encode_reset(&bytes[cuts[k]..cuts[k+1]], &mut self.tmp, &mut self.local);
                ids[used..used+self.tmp.len()].copy_from_slice(&self.tmp);
                used += self.tmp.len();
            }
            offsets[k+1] = used;
        }
        for worker in self.threads[..active].iter_mut().rev() {
            worker.block = worker.rx.recv().map_err(|_| "pool worker failed")?;
            let b = &worker.block;
            ids[used..used+b.ids.len()].copy_from_slice(&b.ids);
            for &pos in &b.ends {
                end += 1;
                offsets[end] = used + pos;
            }
            used += b.ids.len();
        }
        self.interrupted = false;
        Ok(used)
    }
}

impl PairaxPool {
    /// Encode UTF-8 documents from a contiguous buffer. The first and last
    /// byte offsets must be 0 and bytes.len(). Repeated cuts represent empty
    /// documents. Validation errors leave both destinations unchanged.
    pub fn encode_packed_into(&mut self, bytes: &[u8], cuts: &[usize],
                              ids: &mut [u32], offsets: &mut [usize]) -> Result<usize, String> {
        let text = std::str::from_utf8(bytes).map_err(|e| e.to_string())?;
        if self.model.requires_nfc() && !text.is_ascii() {
            return Err("use encode_batch for models requiring NFC normalization".into());
        }
        if let Some(i) = cuts.iter().position(|&x| !text.is_char_boundary(x)) {
            return Err(format!("invalid UTF-8 byte boundary at index {i}"));
        }
        self.encode_batch_into(bytes, cuts, ids, offsets)
    }
}
