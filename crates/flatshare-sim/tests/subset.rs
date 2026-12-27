//! End to end on the 16-trace subset in `testdata/`: the AIPerf port against AIPerf's own replay structure, whole runs
//! and a small queue study against pinned results, and `replay-log` on a simulated run and on a record of AIPerf's own.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use flatshare_core::TierCapacity;
use flatshare_sim::aiperf::{PlanOptions, reference};
use flatshare_sim::corpus::Corpus;
use flatshare_sim::engine::{Engine, KV};
use flatshare_sim::metrics::{self, Summary};
use flatshare_sim::queue::{self, Study};
use flatshare_sim::replay::{Replay, ReplayConfig, ReplayOutput};
use flatshare_sim::replay_log;
use flatshare_sim::scheduler::{QueueOrder, Scheduler, Service};
use serde_json::{Value, json};

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name)
}

fn corpus() -> Corpus {
    Corpus::open(&testdata("weka-x32-sub16"), PlanOptions::default()).unwrap()
}

/// The RTX 5060 Ti's pool and CPU tier.
fn card() -> TierCapacity {
    TierCapacity::rtx_5060_ti(&KV)
}

fn simulate(
    corpus: &mut Corpus,
    replay: ReplayConfig,
    capacity: TierCapacity,
) -> (Summary, ReplayOutput) {
    let scheduler = Scheduler::new(Service::default());
    let out = Replay::new(replay, corpus, Engine::new(capacity), scheduler)
        .run()
        .unwrap();
    (metrics::summarize(capacity, &out), out)
}

/// Collects the differences between two JSON values; numbers agree to 1e-9 relative.
fn diff(path: &str, a: &Value, b: &Value, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for k in x.keys().chain(y.keys().filter(|k| !x.contains_key(*k))) {
                diff(
                    &format!("{path}.{k}"),
                    x.get(k).unwrap_or(&Value::Null),
                    y.get(k).unwrap_or(&Value::Null),
                    out,
                );
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                out.push(format!("{path}: {} vs {} items", x.len(), y.len()));
            }
            for (i, (u, v)) in x.iter().zip(y).enumerate() {
                diff(&format!("{path}[{i}]"), u, v, out);
            }
        }
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            if (x - y).abs() > 1e-9 * x.abs().max(1.0) {
                out.push(format!("{path}: {x} vs {y}"));
            }
        }
        _ if a != b => out.push(format!("{path}: {a} vs {b}")),
        _ => {}
    }
}

#[test]
fn the_replay_structure_matches_aiperf() {
    // testdata/aiperf-0.13.0-sub16.json is AIPerf's own plan (scripts/aiperf_reference.py): 16 lanes,
    // seed 11, think times capped at 120 s, start ratios 0 to 1.
    let golden: Value = serde_json::from_str(
        &std::fs::read_to_string(testdata("aiperf-0.13.0-sub16.json")).unwrap(),
    )
    .unwrap();
    let mut c = corpus();
    let plans: Vec<_> = (0..c.len()).map(|i| c.plan(i).unwrap()).collect();
    let refs: Vec<&_> = plans.iter().map(|p| p.as_ref()).collect();
    let ours = reference::dump(&refs, 16, 11, 0.0, 1.0);
    let by_id = |v: &Value| -> HashMap<String, Value> {
        v["conversations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c["id"].as_str().unwrap().to_owned(), c.clone()))
            .collect()
    };
    let (theirs, mine) = (by_id(&golden), by_id(&ours));
    assert_eq!(theirs.len(), 98);
    let mut problems = Vec::new();
    for (id, conv) in &theirs {
        match mine.get(id) {
            Some(m) => diff(id, conv, m, &mut problems),
            None => problems.push(format!("{id}: missing")),
        }
    }
    problems.extend(
        mine.keys()
            .filter(|id| !theirs.contains_key(*id))
            .map(|id| format!("{id}: not in AIPerf's plan")),
    );
    diff("lanes", &golden["lanes"], &ours["lanes"], &mut problems);
    diff(
        "recycle",
        &golden["recycle"],
        &ours["recycle"],
        &mut problems,
    );
    assert!(
        problems.is_empty(),
        "{} differences, first: {:?}",
        problems.len(),
        &problems[..problems.len().min(10)]
    );
}

/// The default run on the subset, with the CPU tier and without it. The counts are pinned: a change to them is a change
/// to the model.
#[test]
fn a_run_accounts_for_every_prompt_token() {
    let no_tier = TierCapacity {
        cpu_blocks: 0,
        ..card()
    };
    for (capacity, requests, tokens) in [
        (card(), 561, (538_144, 96_816, 105_432)),
        (no_tier, 562, (538_464, 0, 202_512)),
    ] {
        let (s, out) = simulate(&mut corpus(), ReplayConfig::default(), capacity);
        assert_eq!((s.gpu_tokens, s.cpu_tokens, s.computed_tokens), tokens);
        assert_eq!(
            (s.requests, out.records.len()),
            (requests, requests as usize)
        );
        assert_eq!(s.mix.main + s.mix.subagent + s.mix.flattened, s.requests);
        assert_eq!(
            s.gpu_tokens + s.cpu_tokens + s.computed_tokens,
            s.prompt_tokens
        );
        assert_eq!(
            s.prompt_tokens,
            out.records.iter().map(|x| x.prompt_tokens).sum::<u64>()
        );
        let sh = &s.shares;
        assert!((sh.gpu + sh.cpu + sh.computed - 1.0).abs() < 1e-9, "{sh:?}");
        assert!((sh.first_turn + sh.new_context + sh.recomputed - sh.computed).abs() < 1e-9);
        assert!(
            [sh.first_turn, sh.new_context, sh.recomputed]
                .iter()
                .all(|&x| x >= 0.0)
        );
        assert_eq!(s.pcie_restored_bytes, KV.bytes_for_tokens(s.cpu_tokens));
        assert!(s.ttft_ms.p50 <= s.ttft_ms.p90 && s.ttft_ms.p90 <= s.ttft_ms.p99);
        assert!(s.kv_pressure_peak >= s.kv_pressure_mean && s.kv_pressure_mean > 0.0);
        assert_eq!(s.replay.lanes, 16);
    }
}

#[test]
fn a_fixed_seed_gives_the_same_run() {
    let run = |seed| {
        let replay = ReplayConfig {
            seed,
            ..ReplayConfig::default()
        };
        simulate(&mut corpus(), replay, card())
    };
    let ((a, first), (b, second)) = (run(5), run(5));
    assert_eq!(a, b);
    assert_eq!(first.records, second.records);
    // Another seed starts the lanes at other points of their traces.
    assert_ne!(run(6).0.prompt_tokens, a.prompt_tokens);
}

/// The queue study in small: the subset on a card with a 6,000-token pool. At 40 sessions arrival order computes nearly
/// every prompt again, the deadline falls back towards it, no deadline leaves one request waiting for the whole run,
/// and the share does neither. The rows are pinned.
#[test]
fn the_queue_study_reproduces_its_rows() {
    let study = Study {
        traces: testdata("weka-x32-sub16"),
        plan: PlanOptions {
            think_cap_s: Some(10.0),
        },
        capacity: TierCapacity::with_cpu_ratio(&KV, 6_000, 4.0),
        replay: ReplayConfig::default(),
        service: Service {
            budget: "256".parse().unwrap(),
            ..Service::default()
        },
        sessions: vec![16, 40],
        orders: ["arrival", "deadline:20", "deadline:inf", "share:0.25"]
            .map(|order| order.parse::<QueueOrder>().unwrap())
            .to_vec(),
        seeds: vec![11],
    };
    let expected = "\
sessions,order,seed,requests,prompt_tokens_per_s,computed_share,ttft_mean_s,ttft_p50_s,ttft_p90_s,ttft_p99_s,ttft_max_s
16,arrival,11,1417,3117,0.3049,1.61,0.22,3.56,21.39,23.85
16,deadline:20,11,1501,3297,0.3026,0.96,0.20,1.95,18.17,25.00
16,deadline:inf,11,1467,3223,0.2818,1.20,0.19,1.96,21.73,34.72
16,share:0.25,11,1449,3175,0.2935,1.31,0.20,2.91,19.10,28.08
40,arrival,11,1364,2852,0.9677,16.98,10.59,32.50,56.84,58.01
40,deadline:20,11,1651,3450,0.6405,12.02,3.50,33.01,47.48,53.28
40,deadline:inf,11,1820,3677,0.4086,9.33,0.48,13.07,211.75,598.09
40,share:0.25,11,1740,3550,0.4421,10.67,0.66,24.33,186.56,219.89
";
    assert_eq!(queue::csv(&study.run(2).unwrap()), expected);
}

/// `replay-log --timed` on a run whose engine is known: the subset's simulation, written as AIPerf's export. Every trace
/// plays once from its start, so a session tree is a trace. The engine and the step loop are the same, so every request
/// finds the sources and gets the time to first token that the simulation gave it.
#[test]
fn replay_log_serves_a_simulated_run_as_the_simulation_did() {
    let replay = ReplayConfig {
        start_max_ratio: 0.0,
        max_sessions: Some(16),
        duration_s: 1e8,
        grace_s: 0.0,
        ..ReplayConfig::default()
    };
    let mut corpus = corpus();
    let (_, out) = simulate(&mut corpus, replay, card());
    assert!(out.records.len() > 400, "{} requests", out.records.len());
    // The lines are in the order the requests were sent: the lanes' first ones, sent together, in the traces' order.
    let mut records = out.records;
    records.sort_by_key(|r| (r.issued_ns, r.trace, r.conv, r.turn));
    let mut log = String::new();
    for r in &records {
        let plan = corpus.plan(r.trace as usize).unwrap();
        let line = json!({
            "metadata": {
                "conversation_id": plan.convs[r.conv as usize].id,
                "turn_index": r.turn,
                "source_trace_id": plan.trace_id,
                "root_correlation_id": plan.trace_id,
                "benchmark_phase": "profiling",
                "request_start_ns": r.issued_ns,
                "request_end_ns": r.done_ns,
            },
            "metrics": {
                "usage_prompt_tokens": {"value": r.prompt_tokens},
                "usage_prompt_cache_read_tokens": {"value": r.sources.gpu + r.sources.cpu},
                "output_sequence_length": {"value": r.output_tokens},
                "time_to_first_token": {"value": r.ttft_ns as f64 / 1e6},
            },
        });
        log += &format!("{line}\n");
    }
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("simulated-profile-export.jsonl");
    std::fs::write(&path, log).unwrap();
    let scheduler = Scheduler::new(Service::default());
    let replayed =
        replay_log::replay_timed(&mut corpus, &path, Engine::new(card()), scheduler).unwrap();
    assert_eq!(replayed.requests.len(), records.len());
    for (r, simulated) in replayed.requests.iter().zip(&records) {
        assert_eq!(r.sources, simulated.sources, "{r:?}");
        assert_eq!(r.ttft_ms, Some(r.measured_ttft_ms), "{r:?}");
    }
    assert_eq!(replayed.mean_abs_cached_share_error, 0.0);
}

/// One record of a measured run's AIPerf export (`testdata/aiperf-0.13.0-record.jsonl`), on a trace of the subset:
/// `replay-log` reads its identity, its engine counts and its timing, and takes its prompt from the corpus.
#[test]
fn replay_log_reads_a_record_of_aiperfs_export() {
    let log = testdata("aiperf-0.13.0-record.jsonl");
    let replayed = replay_log::replay(&mut corpus(), &log, Engine::new(card())).unwrap();
    let [r] = &replayed.requests[..] else {
        panic!("one request: {:?}", replayed.requests)
    };
    assert_eq!(
        (r.conversation.as_str(), r.turn, r.warmup),
        ("04dba6fe621301a1d01fd63b8d02c9645c48", 5, false)
    );
    assert_eq!(
        (
            r.measured_prompt_tokens,
            r.measured_cached_tokens,
            r.output_tokens
        ),
        (2_397, 2_384, 20)
    );
    assert_eq!(r.measured_ttft_ms, 512.077_520_999_999_9);
    // The corpus's prompt, without the engine's chat template, all computed on an empty engine.
    assert_eq!(r.prompt_tokens, 2_352);
    assert_eq!(
        (r.sources.gpu, r.sources.cpu, r.sources.computed),
        (0, 0, 2_352)
    );
}
