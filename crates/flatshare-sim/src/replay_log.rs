//! A measured AIPerf run (its `profile_export.jsonl`) replayed through the engine model.
//!
//! Every request has the prompt its conversation turn has in the corpus, its measured output length,
//! and one KV namespace per session tree (AIPerf's cache-bust marker). Requests to different models
//! share KV, as they did against one served model.
//! - [`replay`]: every request enters the engine at its measured start and leaves at its measured
//!   end; one that finds no free blocks waits, first come first served. Comparing the hit pattern
//!   with the engine's counters isolates the cache model from the step loop and AIPerf's timing.
//! - [`replay_timed`]: every request is sent at its measured start and served by the step loop
//!   ([`crate::scheduler`]). Comparing its time to first token with the measured one isolates the
//!   step loop from the replay's closed loop.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::io::BufRead;
use std::path::Path;

use serde::Deserialize;

use crate::corpus::Corpus;
use crate::engine::{Engine, EngineRequest, KV, PromptSources};
use crate::prefix::{NodeId, Tokens};
use crate::scheduler::{Outcome, Scheduler};

/// One request of the log.
#[derive(Clone, Debug, PartialEq)]
pub struct LoggedRequest {
    pub conversation: String,
    pub turn: u32,
    pub warmup: bool,
    /// Prompt tokens as the engine counted them (chat template and cache-bust marker included).
    pub measured_prompt_tokens: u64,
    /// Prompt tokens the engine reported as cached, GPU and CPU together.
    pub measured_cached_tokens: u64,
    /// Prompt tokens of the turn in the corpus: hash blocks times the hash block size.
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    /// Where the engine model found the prompt.
    pub sources: PromptSources,
    /// Time to first token as AIPerf measured it, in ms.
    pub measured_ttft_ms: f64,
    /// Time to first token in a timed replay, in ms.
    pub ttft_ms: Option<f64>,
}

/// The log replayed, with totals over its profiling requests.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LogReplay {
    pub requests: Vec<LoggedRequest>,
    pub profiling_requests: u64,
    pub measured_prompt_tokens: u64,
    pub measured_cached_tokens: u64,
    pub prompt_tokens: u64,
    pub sources: PromptSources,
    /// Requests that waited for free blocks, warmup included.
    pub stalls: u64,
    /// Mean over profiling requests of |simulated − measured| cached share of the prompt.
    pub mean_abs_cached_share_error: f64,
}

#[derive(Deserialize)]
struct Record {
    metadata: Metadata,
    metrics: HashMap<String, Metric>,
}

#[derive(Deserialize)]
struct Metadata {
    conversation_id: String,
    turn_index: u32,
    source_trace_id: String,
    root_correlation_id: String,
    benchmark_phase: String,
    request_start_ns: u64,
    request_end_ns: u64,
}

// Some metrics are per-token lists; only scalar ones are read.
#[derive(Deserialize)]
struct Metric {
    value: serde_json::Value,
}

impl Record {
    fn value(&self, name: &str) -> f64 {
        self.metrics
            .get(name)
            .and_then(|m| m.value.as_f64())
            .unwrap_or(0.0)
    }

    fn metric(&self, name: &str) -> u64 {
        self.value(name).max(0.0).round() as u64
    }
}

/// A request of a log as the engine gets it, and its measured start and end.
struct Sent {
    req: EngineRequest,
    start: u64,
    end: u64,
}

/// Reads the requests of `log`: what is known of each, and what the engine gets.
fn read(corpus: &mut Corpus, log: &Path) -> Result<(Vec<LoggedRequest>, Vec<Sent>), String> {
    let err = |e: &dyn std::fmt::Display| format!("{}: {e}", log.display());
    let file = std::fs::File::open(log).map_err(|e| err(&e))?;
    let (mut requests, mut sent) = (Vec::new(), Vec::new());
    let mut trees: HashMap<String, u64> = HashMap::new();
    let mut scratch: Vec<NodeId> = Vec::new();
    for (n, line) in std::io::BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| err(&e))?;
        if line.trim().is_empty() {
            continue;
        }
        let r: Record =
            serde_json::from_str(&line).map_err(|e| err(&format!("line {}: {e}", n + 1)))?;
        let m = &r.metadata;
        let trace = corpus
            .find(&m.source_trace_id)?
            .ok_or_else(|| format!("trace {} is not in the corpus", m.source_trace_id))?;
        let plan = corpus.plan(trace)?;
        let conv = plan
            .conv_index(&m.conversation_id)
            .ok_or_else(|| format!("no conversation {}", m.conversation_id))?;
        let turn = plan.convs[conv as usize]
            .turns
            .get(m.turn_index as usize)
            .ok_or_else(|| format!("{} has no turn {}", m.conversation_id, m.turn_index))?;
        let next = trees.len() as u64;
        let play = *trees.entry(m.root_correlation_id.clone()).or_insert(next);
        let tokens = Tokens::new(plan.block_size, KV.block_tokens as u32);
        let mut req = EngineRequest {
            prompt: Vec::new(),
            prompt_tokens: tokens.prompt_tokens(turn.hash_blocks),
            output_tokens: r.metric("output_sequence_length").max(1),
        };
        plan.prefixes
            .engine_blocks(turn.prompt_end, tokens, play, &mut scratch, &mut req.prompt);
        requests.push(LoggedRequest {
            conversation: m.conversation_id.clone(),
            turn: m.turn_index,
            warmup: m.benchmark_phase == "warmup",
            measured_prompt_tokens: r.metric("usage_prompt_tokens"),
            measured_cached_tokens: r.metric("usage_prompt_cache_read_tokens"),
            prompt_tokens: req.prompt_tokens,
            output_tokens: req.output_tokens,
            sources: PromptSources::default(),
            measured_ttft_ms: r.value("time_to_first_token"),
            ttft_ms: None,
        });
        sent.push(Sent {
            req,
            start: m.request_start_ns,
            end: m.request_end_ns.max(m.request_start_ns),
        });
    }
    Ok((requests, sent))
}

/// Replays the requests of `log` through `engine`, each from its measured start to its measured end.
pub fn replay(corpus: &mut Corpus, log: &Path, mut engine: Engine) -> Result<LogReplay, String> {
    let (mut requests, mut sent) = read(corpus, log)?;
    // (time, a start (after the ends at the same instant), request)
    let mut events: Vec<(u64, bool, usize)> = Vec::with_capacity(2 * sent.len());
    for (i, s) in sent.iter().enumerate() {
        events.push((s.start, true, i));
        events.push((s.end, false, i));
    }
    events.sort_unstable();
    let mut waiting: VecDeque<(usize, EngineRequest)> = VecDeque::new();
    let mut admitted = vec![false; sent.len()];
    // Still waiting for blocks at its measured end: such a request finishes once it is admitted.
    let mut overdue = vec![false; sent.len()];
    for (_, start, i) in events {
        let mut finishing = Vec::new();
        if start {
            let req = std::mem::take(&mut sent[i].req);
            if engine.reject_oversized(&req) {
                continue;
            }
            waiting.push_back((i, req));
        } else if admitted[i] {
            finishing.push(i);
        } else {
            overdue[i] = true;
        }
        loop {
            // Admit what fits now, first come first served.
            while let Some((j, req)) = waiting.pop_front() {
                match engine.admit(j as u64, req) {
                    Ok(admission) => {
                        admitted[j] = true;
                        requests[j].sources = admission.sources;
                        if overdue[j] {
                            finishing.push(j);
                        }
                    }
                    Err(req) => {
                        waiting.push_front((j, req));
                        break;
                    }
                }
            }
            // Then end one request, which may make room for more.
            match finishing.pop() {
                Some(j) => engine.finish(j as u64),
                None => break,
            }
        }
        if start && !admitted[i] {
            engine.stats.stalls += 1;
        }
    }
    totals(requests, &engine)
}

/// Replays the requests of `log` through `engine` and `scheduler`: each is sent at its measured
/// start, reaches the scheduler after its host time and is served from there.
pub fn replay_timed(
    corpus: &mut Corpus,
    log: &Path,
    mut engine: Engine,
    mut scheduler: Scheduler,
) -> Result<LogReplay, String> {
    let (mut requests, mut sent) = read(corpus, log)?;
    let origin = sent.iter().map(|s| s.start).min().unwrap_or(0);
    // (time, a send (0) or an arrival at the scheduler (1), request)
    let mut events: BinaryHeap<Reverse<(u64, u8, usize)>> = sent
        .iter()
        .enumerate()
        .map(|(i, s)| Reverse((s.start - origin, 0, i)))
        .collect();
    let mut wake: Option<u64> = None;
    let mut outcomes = Vec::new();
    loop {
        let event = events.peek().map(|e| e.0);
        let now = match (event, wake) {
            (None, None) => break,
            (Some((t, ..)), Some(w)) => t.min(w),
            (Some((t, ..)), None) => t,
            (None, Some(w)) => w,
        };
        // A step that ends now goes first: the request it finished may be what this one was sent after.
        if let Some((_, stage, i)) = event
            && wake != Some(now)
        {
            events.pop();
            if stage == 0 {
                let req = &sent[i].req;
                if !engine.reject_oversized(req) {
                    let at = now + scheduler.host_ns(req.prompt_tokens, now);
                    events.push(Reverse((at, 1, i)));
                }
                continue;
            }
            scheduler.arrive(i as u64, std::mem::take(&mut sent[i].req), now);
            if scheduler.busy() {
                continue;
            }
        }
        wake = scheduler.run(now, &mut engine, &mut outcomes);
        for outcome in outcomes.drain(..) {
            match outcome {
                Outcome::Admitted { id, admission, .. } => {
                    requests[id as usize].sources = admission.sources;
                }
                Outcome::FirstToken(id) => {
                    let start = sent[id as usize].start - origin;
                    requests[id as usize].ttft_ms = Some((now - start) as f64 / 1e6);
                }
                Outcome::Finished(_) => {}
            }
        }
    }
    totals(requests, &engine)
}

/// Adds the totals over the profiling requests.
fn totals(requests: Vec<LoggedRequest>, engine: &Engine) -> Result<LogReplay, String> {
    if engine.stats.oversized > 0 {
        return Err(format!(
            "{} requests need more KV blocks than the GPU pool's {}",
            engine.stats.oversized,
            engine.gpu_capacity()
        ));
    }
    let mut out = LogReplay {
        stalls: engine.stats.stalls,
        ..LogReplay::default()
    };
    let mut error = 0.0;
    for r in requests.iter().filter(|r| !r.warmup) {
        out.profiling_requests += 1;
        out.measured_prompt_tokens += r.measured_prompt_tokens;
        out.measured_cached_tokens += r.measured_cached_tokens;
        out.prompt_tokens += r.prompt_tokens;
        out.sources.gpu += r.sources.gpu;
        out.sources.cpu += r.sources.cpu;
        out.sources.computed += r.sources.computed;
        let simulated = (r.sources.gpu + r.sources.cpu) as f64 / r.prompt_tokens.max(1) as f64;
        let measured = r.measured_cached_tokens as f64 / r.measured_prompt_tokens.max(1) as f64;
        error += (simulated - measured).abs();
    }
    out.mean_abs_cached_share_error = error / out.profiling_requests.max(1) as f64;
    out.requests = requests;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use flatshare_core::TierCapacity;

    use super::*;
    use crate::aiperf::PlanOptions;
    use crate::trace::{Trace, TraceSource};

    /// A trace of one request whose prompt has `blocks` engine blocks.
    fn trace(id: &str, blocks: u32) -> Trace {
        let ids: Vec<String> = (0..blocks).map(|i| i.to_string()).collect();
        let json = format!(
            r#"{{"id": "{id}", "block_size": 16, "requests": [
                {{"t": 0, "type": "n", "model": "m", "in": {}, "out": 1, "hash_ids": [{}]}}]}}"#,
            16 * blocks,
            ids.join(",")
        );
        Trace::from_json(json.as_bytes()).unwrap()
    }

    #[test]
    fn a_request_waits_for_blocks_and_ends_once_it_has_them() {
        // An 8-block pool. A holds 6 blocks from 0 to 10 s, so B's 4 wait past B's measured end, and C's 8 behind them.
        // When A ends, B is admitted and ends at once, which makes room for C. Sent again, C finds its prompt cached.
        let names = [("a", 6), ("b", 4), ("c", 8)];
        let traces = names.map(|(id, blocks)| trace(id, blocks)).to_vec();
        let mut corpus = Corpus::new(TraceSource::from_traces(traces), PlanOptions::default());
        let sent = [("a", 0, 10), ("b", 1, 2), ("c", 3, 20), ("c", 21, 22)]
            .map(|(id, start, end)| (id, start * 1_000_000_000_u64, end * 1_000_000_000_u64));
        let log: String = sent
            .iter()
            .map(|(id, start, end)| {
                format!(
                    r#"{{"metadata": {{"conversation_id": "{id}", "turn_index": 0, "source_trace_id": "{id}",
                        "root_correlation_id": "{id}", "benchmark_phase": "profiling",
                        "request_start_ns": {start}, "request_end_ns": {end}}}, "metrics": {{}}}}"#
                )
                .replace('\n', " ")
                    + "\n"
            })
            .collect();
        let path = std::env::temp_dir().join(format!("flatshare-sim-log-{}", std::process::id()));
        std::fs::write(&path, log).unwrap();
        let engine = Engine::new(TierCapacity {
            gpu_blocks: 9,
            cpu_blocks: 0,
        });
        let out = replay(&mut corpus, &path, engine);
        std::fs::remove_file(&path).unwrap();
        let out = out.unwrap();
        let sources: Vec<_> = out
            .requests
            .iter()
            .map(|r| (r.sources.gpu, r.sources.computed))
            .collect();
        assert_eq!(sources, [(0, 96), (0, 64), (0, 128), (112, 16)]);
        assert_eq!((out.profiling_requests, out.stalls), (4, 2));
    }
}
