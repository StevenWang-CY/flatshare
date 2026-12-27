//! A run's results: where its prompt tokens came from, how long its requests waited, and what moved between the
//! tiers.

use std::fmt::Write as _;

use flatshare_core::TierCapacity;
use serde::Serialize;

use crate::aiperf::ConvKind;
use crate::engine::{EngineStats, KV};
use crate::replay::{ReplayOutput, ReplayStats};

/// Shares of prompt tokens (each in [0, 1]).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Shares {
    /// Served from the GPU prefix cache.
    pub gpu: f64,
    /// Restored from the CPU tier.
    pub cpu: f64,
    /// Computed: `first_turn + new_context + recomputed`.
    pub computed: f64,
    /// Computed on the first turn of a conversation (a cold, cache-busted session start).
    pub first_turn: f64,
    /// Computed on later turns, in blocks this run had not seen: new context.
    pub new_context: f64,
    /// Computed on later turns, in blocks the run had seen: evicted from every tier (plus the last
    /// block of a fully cached prompt, which vLLM always recomputes).
    pub recomputed: f64,
}

/// The count, mean, percentiles and largest of a sample.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Percentiles {
    pub n: usize,
    pub mean: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub max: f64,
}

impl Percentiles {
    /// Linear-interpolation percentiles (numpy's default).
    pub fn of(mut values: Vec<f64>) -> Self {
        if values.is_empty() {
            return Self::default();
        }
        values.sort_by(f64::total_cmp);
        let at = |p: f64| {
            let rank = p / 100.0 * (values.len() - 1) as f64;
            let lo = rank.floor() as usize;
            let hi = (lo + 1).min(values.len() - 1);
            values[lo] + (rank - lo as f64) * (values[hi] - values[lo])
        };
        Self {
            n: values.len(),
            mean: values.iter().sum::<f64>() / values.len() as f64,
            p50: at(50.0),
            p90: at(90.0),
            p99: at(99.0),
            max: at(100.0),
        }
    }
}

/// Requests by the kind of conversation that sent them.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct RequestMix {
    pub main: u64,
    pub subagent: u64,
    pub flattened: u64,
}

/// The results of one run. Request and token counts, shares, latencies, restored bytes and stalls
/// cover the profiling requests that completed (AIPerf's results); store and eviction counts, and
/// `engine`, cover the whole run, warmup included.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Summary {
    /// vLLM's `num_gpu_blocks` (the pool plus the null block).
    pub gpu_blocks: u64,
    /// Blocks in the CPU tier; 0 for none.
    pub cpu_blocks: u64,
    pub requests: u64,
    pub mix: RequestMix,
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub gpu_tokens: u64,
    pub cpu_tokens: u64,
    pub computed_tokens: u64,
    pub shares: Shares,
    /// Time to first token, including waits for free blocks.
    pub ttft_ms: Percentiles,
    /// The same for resumed turns (every turn after a conversation's first).
    pub resume_ttft_ms: Percentiles,
    /// KV bytes restored from the CPU tier over PCIe.
    pub pcie_restored_bytes: u64,
    /// KV bytes written to the CPU tier.
    pub pcie_stored_bytes: u64,
    pub gpu_evictions: u64,
    pub cpu_evictions: u64,
    /// Requests that waited for free GPU blocks, and how long in total.
    pub stalls: u64,
    pub stall_s: f64,
    /// The live working set over the GPU pool: time-weighted mean and peak.
    pub kv_pressure_mean: f64,
    pub kv_pressure_peak: f64,
    pub replay: ReplayStats,
    pub engine: EngineStats,
}

/// Summarizes the profiling requests of a run at `capacity`.
pub fn summarize(capacity: TierCapacity, run: &ReplayOutput) -> Summary {
    let (replay, engine) = (&run.stats, &run.engine);
    let pool_tokens = (capacity.gpu_blocks * KV.block_tokens).max(1) as f64;
    let mut s = Summary {
        gpu_blocks: capacity.gpu_blocks,
        cpu_blocks: capacity.cpu_blocks,
        pcie_stored_bytes: engine.cpu_stored_blocks * KV.block_bytes(),
        gpu_evictions: engine.gpu_evictions,
        cpu_evictions: engine.cpu_evictions,
        kv_pressure_mean: replay.working_set_mean_tokens / pool_tokens,
        kv_pressure_peak: replay.working_set_peak_tokens as f64 / pool_tokens,
        replay: replay.clone(),
        engine: engine.clone(),
        ..Default::default()
    };
    let (mut first, mut recomputed) = (0u64, 0u64);
    let mut ttft = Vec::with_capacity(run.records.len());
    let mut resume = Vec::new();
    for r in &run.records {
        s.requests += 1;
        match r.kind {
            ConvKind::Root => s.mix.main += 1,
            ConvKind::Subagent => s.mix.subagent += 1,
            ConvKind::Flat => s.mix.flattened += 1,
        }
        s.prompt_tokens += r.prompt_tokens;
        s.output_tokens += r.output_tokens;
        s.gpu_tokens += r.sources.gpu;
        s.cpu_tokens += r.sources.cpu;
        s.computed_tokens += r.sources.computed;
        let ms = r.ttft_ns as f64 / 1e6;
        ttft.push(ms);
        if r.turn == 0 {
            first += r.sources.computed;
        } else {
            recomputed += r.recomputed.min(r.sources.computed);
            resume.push(ms);
        }
        if r.blocked_ns > 0 {
            s.stalls += 1;
            s.stall_s += r.blocked_ns as f64 / 1e9;
        }
    }
    let share = |tokens: u64| tokens as f64 / s.prompt_tokens.max(1) as f64;
    s.shares = Shares {
        gpu: share(s.gpu_tokens),
        cpu: share(s.cpu_tokens),
        computed: share(s.computed_tokens),
        first_turn: share(first),
        new_context: share(s.computed_tokens - first - recomputed),
        recomputed: share(recomputed),
    };
    s.ttft_ms = Percentiles::of(ttft);
    s.resume_ttft_ms = Percentiles::of(resume);
    s.pcie_restored_bytes = KV.bytes_for_tokens(s.cpu_tokens);
    s
}

/// CSV header and one row per summary.
pub fn csv<'a>(summaries: impl IntoIterator<Item = &'a Summary>) -> String {
    let mut text = String::from(
        "gpu_blocks,cpu_blocks,requests,prompt_tokens,gpu_share,cpu_share,computed_share,first_turn_share,new_context_share,\
         recomputed_share,ttft_p50_ms,ttft_p90_ms,ttft_p99_ms,resume_ttft_p50_ms,resume_ttft_p90_ms,\
         resume_ttft_p99_ms,pcie_restored_bytes,pcie_stored_bytes,gpu_evictions,cpu_evictions,stalls,\
         kv_pressure_mean,kv_pressure_peak\n",
    );
    for s in summaries {
        let sh = &s.shares;
        writeln!(
            text,
            "{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{},{},{},{},{},{:.4},{:.4}",
            s.gpu_blocks,
            s.cpu_blocks,
            s.requests,
            s.prompt_tokens,
            sh.gpu,
            sh.cpu,
            sh.computed,
            sh.first_turn,
            sh.new_context,
            sh.recomputed,
            s.ttft_ms.p50,
            s.ttft_ms.p90,
            s.ttft_ms.p99,
            s.resume_ttft_ms.p50,
            s.resume_ttft_ms.p90,
            s.resume_ttft_ms.p99,
            s.pcie_restored_bytes,
            s.pcie_stored_bytes,
            s.gpu_evictions,
            s.cpu_evictions,
            s.stalls,
            s.kv_pressure_mean,
            s.kv_pressure_peak,
        )
        .expect("writing to a String");
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_interpolate_like_numpy() {
        let p = Percentiles::of(vec![4.0, 1.0, 3.0, 2.0]);
        assert_eq!((p.n, p.mean, p.p50), (4, 2.5, 2.5));
        assert!((p.p90 - 3.7).abs() < 1e-12);
        assert!((p.p99 - 3.97).abs() < 1e-12);
        assert_eq!(p.max, 4.0);
        assert_eq!(Percentiles::of(vec![]).n, 0);
    }
}
