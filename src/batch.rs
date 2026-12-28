use crate::{PairaxScratch, PairaxTokenizer};
use std::thread;

impl PairaxTokenizer {
    /// Encode concatenated documents with byte boundaries including both sentinels.
    /// Provide at least one output slot per input byte. Returns the used ID count.
    /// Output offsets index IDs. Warm state requires one sequential worker.
    pub fn encode_batch_into(
        &self, bytes: &[u8], cuts: &[usize], ids: &mut [u32], offsets: &mut [usize],
        scratch: &mut PairaxScratch, workers: usize, reset: bool,
    ) -> Result<usize, String> {
        if cuts.first() != Some(&0) || cuts.last() != Some(&bytes.len())
            || cuts.windows(2).any(|p| p[0] > p[1])
            || offsets.len() != cuts.len() || ids.len() < bytes.len()
            || !(1..=64).contains(&workers) || (!reset && workers != 1)
        {
            return Err("invalid batch shape, capacity or worker policy".into());
        }
        offsets[0] = 0;
        let n = cuts.len() - 1;
        if n == 0 || bytes.is_empty() {
            offsets.fill(0);
            return Ok(0);
        }
        let count = workers.min(n).min(thread::available_parallelism().map_or(1, usize::from));
        // Each contiguous range owns one ID slot per input byte. Within it
        // write densely, then close inter-worker gaps in original order.
        let mut ranges = vec![0];
        for i in 1..count {
            let target = (bytes.len() as u128 * i as u128 / count as u128) as usize;
            let end = cuts.partition_point(|&x| x < target);
            if end > *ranges.last().unwrap() && end < n && cuts[end] < bytes.len() {
                ranges.push(end);
            }
        }
        ranges.push(n);
        let run = |start: usize, out: &mut [u32], lengths: &mut [usize], scr: &mut PairaxScratch| {
            let mut tmp = Vec::new();
            let mut cursor = 0;
            for (i, len) in lengths.iter_mut().enumerate() {
                let k = start + i;
                let doc = &bytes[cuts[k]..cuts[k+1]];
                *len = if doc.is_empty() { 0 } else if reset {
                    self.encode_reset(doc, &mut tmp, scr)
                } else {
                    self.encode_warm(doc, &mut tmp, scr)
                };
                out[cursor..cursor+*len].copy_from_slice(&tmp[..*len]);
                cursor += *len;
            }
        };
        thread::scope(|scope| -> Result<(), String> {
            let mut dst = &mut ids[..bytes.len()];
            let mut lens = &mut offsets[1..];
            for pair in ranges.windows(2).rev() {
                let lo = pair[0];
                let (left, out) = dst.split_at_mut(cuts[lo]);
                let (prev, lengths) = lens.split_at_mut(lo);
                dst = left;
                lens = prev;
                if lo == 0 {
                    run(lo, out, lengths, scratch);
                } else {
                    thread::Builder::new().spawn_scoped(scope, move || {
                        run(lo, out, lengths, &mut self.new_scratch())
                    }).map_err(|e| e.to_string())?;
                }
            }
            Ok(())
        })?;
        let mut used = 0;
        for pair in ranges.windows(2) {
            let start = cuts[pair[0]];
            let dst = used;
            for len in &mut offsets[pair[0]+1..=pair[1]] {
                used += *len;
                *len = used;
            }
            if start != dst {
                ids.copy_within(start..start+(used-dst), dst);
            }
        }
        Ok(used)
    }
}

