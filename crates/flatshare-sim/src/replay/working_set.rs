//! The live working set: the distinct full blocks in the latest prompt of every live stream. The replay integrates
//! its size over the profiling window and keeps its peak.

use super::ReplayStats;
use crate::engine::KV;
use crate::prefix::{BlockId, IdMap};

#[derive(Debug, Default)]
pub(super) struct WorkingSet {
    /// Each block with the number of live streams whose latest prompt holds it.
    blocks: IdMap<u32>,
    /// Where `integral` has reached.
    last_change: u64,
    /// The working set's size integrated over the profiling window, in blocks × ns.
    integral: f64,
    /// Its peak size in the profiling window, in blocks.
    peak: usize,
}

impl WorkingSet {
    /// A stream's latest prompt is `prompt`, which joins the set.
    pub fn add(&mut self, prompt: &[BlockId]) {
        for &b in prompt {
            *self.blocks.entry(b).or_insert(0) += 1;
        }
    }

    /// A prompt that is no longer a stream's latest leaves the set.
    pub fn remove(&mut self, prompt: &[BlockId]) {
        for b in prompt {
            if let Some(n) = self.blocks.get_mut(b) {
                *n -= 1;
                if *n == 0 {
                    self.blocks.remove(b);
                }
            }
        }
    }

    /// Profiling starts at `at`: the integral starts there, and the peak from the set's size then.
    pub fn start(&mut self, at: u64) {
        self.last_change = at;
        self.peak = self.blocks.len();
    }

    /// Notes the set's size for its peak, in the profiling window.
    pub fn observe_peak(&mut self) {
        self.peak = self.peak.max(self.blocks.len());
    }

    /// Integrates the set from where the integral has reached to `at`, or to the profiling window's `end`.
    pub fn advance(&mut self, at: u64, end: u64) {
        let to = at.min(end);
        if to > self.last_change {
            self.integral += self.blocks.len() as f64 * (to - self.last_change) as f64;
            self.last_change = to;
        }
    }

    /// Writes the set's mean over a profiling window of `window` ns, and its peak, into `stats`.
    pub fn finish(&self, window: f64, stats: &mut ReplayStats) {
        stats.working_set_mean_tokens = self.integral / window * KV.block_tokens as f64;
        stats.working_set_peak_tokens = self.peak as u64 * KV.block_tokens;
    }
}
