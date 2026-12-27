//! The step-time model: how long one engine step takes from what it carries, and the host time a request spends before
//! the engine first schedules it.
//!
//! vLLM 0.32 serves requests in steps: one forward pass computes a chunk of every scheduled prefill
//! and one token of every scheduled decode. A step that computes `T` tokens takes
//!
//! ```text
//! step = step_ms + us_per_token·T + ns_per_pair·P + ns_per_context·K  (+ mixed_ms)
//! ```
//!
//! - `step_ms`: reading the weights and launching the pass, once per step;
//! - `us_per_token`: the linear layers, per computed token;
//! - `ns_per_pair`: attention compute, per pair of a computed token and a token it attends to (its
//!   cached context and, causally, its own chunk), `P` in all;
//! - `ns_per_context`: attention memory, per token of KV a scheduled request reads (its context after
//!   the step), `K` in all. It is most of what a decode adds to a step;
//! - `mixed_ms`: once more for a step that carries both a prefill chunk and a decode. It is measured,
//!   not derived: such steps take this much longer than the other terms say.
//!
//! Before its first step, a request spends host time: the API server, the tunnel, tokenization and
//! block hashing, linear in its prompt tokens, and `host_per_decode_ms` more for every request
//! decoding meanwhile, whose tokens the API server streams. A load from the CPU tier comes before the
//! rest of the prompt is computed, and the step loop stalls for `restore_stall` of it.

use serde::{Deserialize, Serialize};

/// A latency that grows linearly with a token count: `ms + us_per_token · tokens`, in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Linear {
    pub ms: f64,
    pub us_per_token: f64,
}

impl Linear {
    /// The latency at `tokens`, in milliseconds.
    pub fn at(&self, tokens: u64) -> f64 {
        self.ms + self.us_per_token * tokens as f64 / 1e3
    }
}

/// What one step carries, as the model counts it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepLoad {
    /// Tokens computed: every prefill chunk and one per decode.
    pub tokens: u64,
    /// Attention pairs: each computed token times the tokens it attends to.
    pub pairs: u64,
    /// KV tokens read: the context of every scheduled request after the step.
    pub context: u64,
    pub prefills: u32,
    pub decodes: u32,
}

impl StepLoad {
    /// Adds a prefill chunk of `tokens` tokens after `cached` tokens of its context.
    pub fn add_prefill(&mut self, tokens: u64, cached: u64) {
        self.add(tokens, cached);
        self.prefills += 1;
    }

    /// Adds a decode after `context` tokens.
    pub fn add_decode(&mut self, context: u64) {
        self.add(1, context);
        self.decodes += 1;
    }

    fn add(&mut self, tokens: u64, cached: u64) {
        self.tokens += tokens;
        self.pairs += tokens * cached + tokens * (tokens + 1) / 2;
        self.context += cached + tokens;
    }

    /// Whether the step carries both a prefill chunk and a decode.
    pub fn mixed(&self) -> bool {
        self.prefills > 0 && self.decodes > 0
    }
}

/// The fitted cost of an engine step, and of a request's host time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepCost {
    /// Fixed cost of a step, in milliseconds.
    pub step_ms: f64,
    /// Per computed token, in microseconds.
    pub us_per_token: f64,
    /// Per attention pair, in nanoseconds.
    pub ns_per_pair: f64,
    /// Per token of KV read, in nanoseconds.
    pub ns_per_context: f64,
    /// Extra fixed cost of a step that carries both a prefill chunk and a decode, in milliseconds.
    pub mixed_ms: f64,
    /// Host time before the engine first schedules a request, by its prompt tokens.
    pub host: Linear,
    /// Extra host time for every request decoding when a request arrives, in milliseconds.
    pub host_per_decode_ms: f64,
    /// The share of a CPU restore's transfer time for which the step loop stalls.
    pub restore_stall: f64,
}

impl StepCost {
    /// An RTX 5060 Ti 16 GB serving Qwen3-4B-Instruct-2507-FP8 on vLLM 0.32.0, fitted on 2026-10-22 by
    /// `crates/flatshare-sim/scripts/fit_step_cost.py` on three runs of 8, 16 and 24 sessions, each on a freshly
    /// started engine (the flatshare-sim README).
    ///
    /// - The step terms and `host` are fitted together, weighted equally on relative error, to 46,315 decode-only
    ///   steps (the client's gaps between tokens while every request in flight was decoding), 517 requests that ran
    ///   alone and 14 measurements of an idle engine; the median error of each set is within 1.2%.
    ///   `ns_per_context` is 147,456 bytes of KV per token read at 343 GB/s, where the card's memory gives 448.
    /// - `mixed_ms`: the median excess of 1,443 decode steps beside one long prefill.
    /// - `host_per_decode_ms`: 92 GPU hits that arrived while only decodes ran, by how many decoded.
    /// - `restore_stall`: 36 restores of 2,000 tokens or more with only decodes beside them. Over each, a request
    ///   decoding across it fell behind the decode-step model by 0.80 of the transfer (median; quartiles 0.74 and
    ///   0.94).
    pub const fn rtx_5060_ti() -> Self {
        Self {
            step_ms: 11.56,
            us_per_token: 47.99,
            ns_per_pair: 14.17,
            ns_per_context: 429.3,
            mixed_ms: 7.6,
            host: Linear {
                ms: 29.6,
                us_per_token: 7.994,
            },
            host_per_decode_ms: 6.5,
            restore_stall: 0.8,
        }
    }

    /// The duration of a step carrying `load`, in milliseconds.
    pub fn step_ms(&self, load: &StepLoad) -> f64 {
        let mixed = if load.mixed() { self.mixed_ms } else { 0.0 };
        self.step_ms
            + mixed
            + self.us_per_token * load.tokens as f64 / 1e3
            + self.ns_per_pair * load.pairs as f64 / 1e6
            + self.ns_per_context * load.context as f64 / 1e6
    }

    /// The duration of a step carrying only a prefill chunk of `tokens` tokens after `cached` tokens
    /// of its context, in milliseconds.
    pub fn chunk_ms(&self, tokens: u64, cached: u64) -> f64 {
        let mut load = StepLoad::default();
        load.add_prefill(tokens, cached);
        self.step_ms(&load)
    }

    /// Host time of a request with `prompt_tokens` tokens sent while `decoding` requests decode, in
    /// milliseconds.
    pub fn host_ms(&self, prompt_tokens: u64, decoding: u64) -> f64 {
        (self.host.at(prompt_tokens) + self.host_per_decode_ms * decoding as f64).max(0.0)
    }

    /// The steps a lone prefill of `tokens` tokens after `cached` takes, in milliseconds, in chunks
    /// of at most `chunk` tokens.
    pub fn prefill_ms(&self, tokens: u64, cached: u64, chunk: u64) -> f64 {
        let (mut left, mut cached, mut ms) = (tokens, cached, 0.0);
        while left > 0 {
            let n = left.min(chunk.max(1));
            ms += self.chunk_ms(n, cached);
            cached += n;
            left -= n;
        }
        ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The RTX 5060 Ti's step budget when it was measured.
    const BUDGET: u64 = 512;

    #[test]
    fn a_step_adds_its_tokens_pairs_and_context() {
        let mut load = StepLoad::default();
        // A 256-token chunk after 1,000 cached tokens, and a decode at context 3,000.
        load.add_prefill(256, 1_000);
        assert!(!load.mixed());
        load.add_decode(3_000);
        assert!(load.mixed());
        assert_eq!(load.tokens, 257);
        assert_eq!(load.pairs, 256 * 1_000 + 256 * 257 / 2 + 3_001);
        assert_eq!(load.context, 1_256 + 3_001);
        let cost = StepCost::rtx_5060_ti();
        let expected = cost.step_ms
            + cost.mixed_ms
            + cost.us_per_token * 0.257
            + cost.ns_per_pair * load.pairs as f64 / 1e6
            + cost.ns_per_context * load.context as f64 / 1e6;
        assert!((cost.step_ms(&load) - expected).abs() < 1e-9);
    }

    #[test]
    fn a_decode_step_grows_with_the_context_it_reads() {
        // The decode-only steps the fit used (p50): 13.7 ms for one request at 3.5-4.5k tokens of
        // context, 15.3 ms for two at 7-11k together.
        let cost = StepCost::rtx_5060_ti();
        let decodes = |contexts: &[u64]| {
            let mut load = StepLoad::default();
            for &c in contexts {
                load.add_decode(c);
            }
            cost.step_ms(&load)
        };
        let one = decodes(&[3_900]);
        assert!((one - 13.7).abs() < 0.5, "{one}");
        let two = decodes(&[3_300, 5_400]);
        assert!((two - 15.3).abs() < 0.5, "{two}");
    }

    #[test]
    fn alone_it_reproduces_an_idle_engines_first_tokens() {
        // `flatshare-bench tiers` on the card, 2026-10-22, medians in ms: a prompt found on the GPU but for its last
        // block, and one computed whole. Its requests send token ids, which cost the host less than a chat's.
        const HOST: Linear = Linear {
            ms: 22.7,
            us_per_token: 3.11,
        };
        let cost = StepCost::rtx_5060_ti();
        for (tokens, hit, computed) in [
            (2_048, 40.0, 198.0),
            (4_096, 48.0, 437.0),
            (8_192, 64.0, 1_114.0),
            (16_384, 97.0, 3_264.0),
            (24_576, 128.0, 6_506.0),
            (31_744, 156.0, 10_239.0),
        ] {
            for (measured, cached) in [(hit, tokens - 16), (computed, 0)] {
                let model = HOST.at(tokens) + cost.prefill_ms(tokens - cached, cached, BUDGET);
                assert!(
                    (model - measured).abs() <= (0.12 * measured).max(10.0),
                    "{tokens} tokens, {cached} cached: {model:.1} vs {measured}"
                );
            }
        }
    }

    #[test]
    fn a_chunk_costs_more_the_longer_the_context_it_attends_to() {
        let cost = StepCost::rtx_5060_ti();
        // A 512-token chunk: 38 ms on an empty context, 269 ms after 30,000 tokens, where attention
        // over the context is most of the step. A token budget prices both the same.
        let empty = cost.chunk_ms(512, 0);
        let deep = cost.chunk_ms(512, 30_000);
        assert!((empty - 38.2).abs() < 0.5, "{empty}");
        assert!((deep - 268.7).abs() < 0.5, "{deep}");
        // A prefill is its chunks' steps, each after the ones before it.
        assert_eq!(cost.prefill_ms(0, 30_000, BUDGET), 0.0);
        assert_eq!(cost.prefill_ms(512, 30_000, BUDGET), deep);
        let two = cost.prefill_ms(1_024, 30_000, BUDGET);
        assert!((two - deep - cost.chunk_ms(512, 30_512)).abs() < 1e-9);
    }

    #[test]
    fn a_lone_prefill_runs_in_budget_sized_steps() {
        // 512 + 512 + 176 tokens, each attending to the context before it.
        let cost = StepCost::rtx_5060_ti();
        let expected: f64 = [(512, 1_000), (512, 1_512), (176, 2_024)]
            .iter()
            .map(|&(tokens, cached)| cost.chunk_ms(tokens, cached))
            .sum();
        assert!((cost.prefill_ms(1_200, 1_000, BUDGET) - expected).abs() < 1e-9);
    }
}
