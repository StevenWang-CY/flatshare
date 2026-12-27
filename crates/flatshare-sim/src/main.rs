//! `flatshare-sim`: replays coding-agent sessions through a model of vLLM's KV cache and step loop.

use std::fmt::Write as _;
use std::num::ParseIntError;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::str::FromStr;

use clap::{Args, Parser, Subcommand};
use flatshare_core::{
    Linear, RTX_5060_TI_CPU_BYTES, RTX_5060_TI_POOL_TOKENS, StepCost, TierCapacity,
};
use flatshare_sim::aiperf::{ConvKind, PlanOptions, reference};
use flatshare_sim::corpus::Corpus;
use flatshare_sim::engine::{Engine, KV};
use flatshare_sim::metrics::{self, Percentiles, Summary};
use flatshare_sim::queue::{self, Study};
use flatshare_sim::replay::{Replay, ReplayConfig, RequestRecord};
use flatshare_sim::replay_log::{self, LoggedRequest};
use flatshare_sim::scheduler::{QueueOrder, Scheduler, Service, StepBudget};
use serde::Deserialize;
use serde_json::json;

#[derive(Parser)]
#[command(
    name = "flatshare-sim",
    version,
    about = "Replays coding-agent sessions through a model of vLLM's KV cache and step loop"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Replays the sessions once per CPU tier size: where their prompt tokens came from, and how long their requests
    /// waited.
    Run(RunArgs),
    /// Replays the sessions under each order of the waiting queue, at each session count: the served prompt tokens and
    /// the waits.
    Queue(QueueArgs),
    /// Replays a measured AIPerf run (its profile_export.jsonl) through the engine model.
    ReplayLog(LogArgs),
    /// Dumps AIPerf's replay structure and lane plan as the simulator builds it, in the format of
    /// scripts/aiperf_reference.py, to check the port against AIPerf.
    #[command(hide = true)]
    AiperfPlan(PlanArgs),
}

#[derive(Args)]
struct ReplayArgs {
    /// Weka traces: a directory of <trace id>.json (as `flatshare-bench scale-traces` writes them) or a JSONL file.
    traces: PathBuf,
    /// Profiling duration in seconds.
    #[arg(long, default_value_t = 600.0, value_parser = positive)]
    duration: f64,
    /// Grace period after the duration, in seconds.
    #[arg(long, default_value_t = 60.0, value_parser = non_negative)]
    grace: f64,
    /// Cap on every think-time delay in seconds (`interTurnDelayCapSeconds`); 0 for none.
    #[arg(long, default_value_t = 120.0, value_parser = non_negative)]
    think_cap: f64,
    /// `trajectoryStartMinRatio`.
    #[arg(long, default_value_t = 0.0, value_parser = ratio)]
    start_min: f64,
    /// `trajectoryStartMaxRatio`.
    #[arg(long, default_value_t = 1.0, value_parser = ratio)]
    start_max: f64,
    /// Align each lane's first requests on its snapshot instant instead of sending the earliest at once
    /// (`burstPhaseStarts: false`).
    #[arg(long)]
    spread_starts: bool,
    /// `systemIdleGapCapSeconds`; 0 for none.
    #[arg(long, default_value_t = 10.0, value_parser = non_negative)]
    idle_cap: f64,
    /// Recycle no lane once this many session plays have started, the initial lanes included; every lane starts its
    /// first play.
    #[arg(long)]
    max_sessions: Option<u64>,
}

impl ReplayArgs {
    fn plan_options(&self) -> PlanOptions {
        PlanOptions {
            think_cap_s: (self.think_cap > 0.0).then_some(self.think_cap),
        }
    }

    /// The replay at `concurrency` sessions and `seed`.
    fn config(&self, concurrency: usize, seed: u64) -> ReplayConfig {
        ReplayConfig {
            concurrency,
            duration_s: self.duration,
            grace_s: self.grace,
            start_min_ratio: self.start_min,
            start_max_ratio: self.start_max,
            burst_starts: !self.spread_starts,
            system_idle_cap_s: (self.idle_cap > 0.0).then_some(self.idle_cap),
            seed,
            max_sessions: self.max_sessions,
        }
    }
}

#[derive(Args)]
struct CapacityArgs {
    /// GPU pool in tokens.
    #[arg(long, default_value_t = RTX_5060_TI_POOL_TOKENS, value_parser = count::<u64>)]
    pool_tokens: u64,
    /// CPU tier size as a multiple of the pool, 0 for none; `run` takes several, e.g. `--cpu-ratio 2,4,8`. Default:
    /// 20 GiB.
    #[arg(long = "cpu-ratio", value_delimiter = ',', value_parser = non_negative)]
    cpu_ratios: Vec<f64>,
    /// CPU tier size in GiB, instead of a ratio.
    #[arg(long, conflicts_with = "cpu_ratios", value_parser = non_negative)]
    cpu_gib: Option<f64>,
}

impl CapacityArgs {
    /// One capacity per CPU tier size.
    fn each(&self) -> Vec<TierCapacity> {
        if !self.cpu_ratios.is_empty() {
            let at = |&ratio: &f64| TierCapacity::with_cpu_ratio(&KV, self.pool_tokens, ratio);
            return self.cpu_ratios.iter().map(at).collect();
        }
        let cpu_bytes = self.cpu_gib.map_or(RTX_5060_TI_CPU_BYTES, |gib| {
            (gib * (1u64 << 30) as f64) as u64
        });
        vec![TierCapacity {
            gpu_blocks: self.pool_tokens / KV.block_tokens,
            cpu_blocks: KV.blocks_in_bytes(cpu_bytes),
        }]
    }

    /// The capacity of a command that runs at one CPU tier size.
    fn one(&self) -> Result<TierCapacity, String> {
        match self.each()[..] {
            [capacity] => Ok(capacity),
            _ => Err("this command takes one --cpu-ratio".into()),
        }
    }
}

#[derive(Args)]
struct ServiceArgs {
    /// The step budget, TOKENS or TOKENS/THRESHOLD: vLLM's max_num_batched_tokens and long_prefill_token_threshold. The
    /// serving profile's is 256.
    #[arg(long, default_value_t = StepBudget::default())]
    step_budget: StepBudget,
    /// The step times: the JSON that scripts/fit_step_cost.py writes. Default: the RTX 5060 Ti's.
    #[arg(long)]
    step_costs: Option<PathBuf>,
    /// The card's tier measurements, for how long a restore takes: the summary.json that `flatshare-bench tiers` writes.
    /// Default: the RTX 5060 Ti's.
    #[arg(long)]
    costs: Option<PathBuf>,
}

impl ServiceArgs {
    /// The step loop with these settings, admitting in the order `queue`.
    fn service(&self, queue: QueueOrder) -> Result<Service, String> {
        let mut service = Service {
            budget: self.step_budget,
            queue,
            ..Service::default()
        };
        if let Some(path) = &self.step_costs {
            service.steps = step_costs(path)?;
        }
        if let Some(path) = &self.costs {
            service.restore = restore_cost(path)?;
        }
        Ok(service)
    }
}

#[derive(Args)]
struct RunArgs {
    #[command(flatten)]
    replay: ReplayArgs,
    /// Live agent sessions (AIPerf's lanes).
    #[arg(long, default_value_t = 16, value_parser = count::<usize>)]
    concurrency: usize,
    /// AIPerf's `randomSeed`.
    #[arg(long, default_value_t = 11)]
    seed: u64,
    #[command(flatten)]
    capacity: CapacityArgs,
    #[command(flatten)]
    service: ServiceArgs,
    /// The waiting queue's order: arrival, share:X (X of the prefill for the longest wait, and the least left first
    /// otherwise; the serving profile's is share:0.25) or deadline:SECONDS.
    #[arg(long, default_value_t = QueueOrder::Arrival)]
    queue: QueueOrder,
    /// Write the JSON summary to this file.
    #[arg(long)]
    json: Option<PathBuf>,
    /// Write one CSV row per CPU tier size to this file.
    #[arg(long)]
    csv: Option<PathBuf>,
    /// Write one CSV row per profiling request to this file.
    #[arg(long)]
    requests: Option<PathBuf>,
}

#[derive(Args)]
struct QueueArgs {
    #[command(flatten)]
    replay: ReplayArgs,
    #[command(flatten)]
    capacity: CapacityArgs,
    #[command(flatten)]
    service: ServiceArgs,
    /// Session counts.
    #[arg(long, value_delimiter = ',', default_value = "16,24,32,40", value_parser = count::<usize>)]
    sessions: Vec<usize>,
    /// Queue orders, as `run --queue` takes them.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "arrival,deadline:120,deadline:inf,share:0.25"
    )]
    orders: Vec<QueueOrder>,
    /// Seeds; each row printed is their mean.
    #[arg(long, value_delimiter = ',', default_value = "31,33,36")]
    seeds: Vec<u64>,
    /// Runs at once. Default: the machine's cores.
    #[arg(long, value_parser = count::<usize>)]
    jobs: Option<usize>,
    /// Write one row per run to this CSV file.
    #[arg(long)]
    csv: Option<PathBuf>,
}

#[derive(Args)]
struct LogArgs {
    /// The Weka traces the run replayed.
    traces: PathBuf,
    /// The run's per-request records: AIPerf's profile_export.jsonl.
    log: PathBuf,
    #[command(flatten)]
    capacity: CapacityArgs,
    /// Send each request at its measured start and serve it with the step loop, instead of holding it in the engine from
    /// its measured start to its measured end; reports time to first token.
    #[arg(long)]
    timed: bool,
    /// The step times for `--timed`, as for `run`.
    #[arg(long, requires = "timed")]
    step_costs: Option<PathBuf>,
    /// Write one CSV row per request to this file.
    #[arg(long)]
    csv: Option<PathBuf>,
}

// The options of scripts/aiperf_reference.py, under run's names.
#[derive(Args)]
struct PlanArgs {
    /// A directory of <trace id>.json or a JSONL file.
    traces: PathBuf,
    /// Lanes to plan (the script's `--concurrency`).
    #[arg(long, default_value_t = 16, value_parser = count::<usize>)]
    concurrency: usize,
    /// AIPerf's `randomSeed` (`--seed`).
    #[arg(long, default_value_t = 11)]
    seed: u64,
    /// `interTurnDelayCapSeconds` (`--cap`). Unlike `run`'s, 0 caps every delay at 0, as AIPerf does.
    #[arg(long, default_value_t = 120.0, value_parser = non_negative)]
    think_cap: f64,
    /// `trajectoryStartMinRatio` (`--min-ratio`).
    #[arg(long, default_value_t = 0.0, value_parser = ratio)]
    start_min: f64,
    /// `trajectoryStartMaxRatio` (`--max-ratio`).
    #[arg(long, default_value_t = 1.0, value_parser = ratio)]
    start_max: f64,
    /// Plan only the first N traces.
    #[arg(long)]
    limit: Option<usize>,
}

/// A count of at least one: of lanes, sessions, threads or tokens.
fn count<T>(s: &str) -> Result<T, String>
where
    T: FromStr<Err = ParseIntError> + PartialEq + From<u8>,
{
    let n: T = s.parse().map_err(|e: ParseIntError| e.to_string())?;
    if n == T::from(0) {
        Err("must be at least 1".into())
    } else {
        Ok(n)
    }
}

/// A finite number above zero: a duration in seconds.
fn positive(s: &str) -> Result<f64, String> {
    let x = number(s)?;
    if x > 0.0 {
        Ok(x)
    } else {
        Err("must be above 0".into())
    }
}

/// A finite number of zero or more: a grace period, a cap, a CPU tier's size.
fn non_negative(s: &str) -> Result<f64, String> {
    let x = number(s)?;
    if x >= 0.0 {
        Ok(x)
    } else {
        Err("must be 0 or more".into())
    }
}

/// A share of a trace's time span, from 0 to 1.
fn ratio(s: &str) -> Result<f64, String> {
    let x = number(s)?;
    if (0.0..=1.0).contains(&x) {
        Ok(x)
    } else {
        Err("must be from 0 to 1".into())
    }
}

fn number(s: &str) -> Result<f64, String> {
    let x: f64 = s
        .parse()
        .map_err(|e: std::num::ParseFloatError| e.to_string())?;
    if x.is_finite() {
        Ok(x)
    } else {
        Err("must be a finite number".into())
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Run(args) => run(args),
        Command::Queue(args) => queue_study(args),
        Command::ReplayLog(args) => replay_log(args),
        Command::AiperfPlan(args) => aiperf_plan(args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("flatshare-sim: {e}");
            ExitCode::FAILURE
        }
    }
}

/// An error about the file at `path`.
fn named(path: &Path, e: &dyn std::fmt::Display) -> String {
    format!("{}: {e}", path.display())
}

fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| named(path, &e))
}

fn write(path: &Path, text: &str) -> Result<(), String> {
    std::fs::write(path, text).map_err(|e| named(path, &e))
}

/// The step times in `path`, a JSON object with `StepCost`'s fields.
fn step_costs(path: &Path) -> Result<StepCost, String> {
    serde_json::from_str(&read(path)?).map_err(|e| named(path, &e))
}

/// How long a restore from the CPU tier takes, from the summary at `path` that `flatshare-bench tiers` wrote.
fn restore_cost(path: &Path) -> Result<Linear, String> {
    #[derive(Deserialize)]
    struct Summary {
        fits: Fits,
    }
    #[derive(Deserialize)]
    struct Fits {
        cpu_over_gpu: Linear,
    }
    let summary: Summary = serde_json::from_str(&read(path)?).map_err(|e| named(path, &e))?;
    Ok(summary.fits.cpu_over_gpu)
}

fn run(args: RunArgs) -> Result<(), String> {
    let replay = args.replay.config(args.concurrency, args.seed);
    let service = args.service.service(args.queue)?;
    let mut corpus = Corpus::open(&args.replay.traces, args.replay.plan_options())?;
    println!("{}", header());
    let mut runs = Vec::new();
    for capacity in args.capacity.each() {
        let (engine, scheduler) = (Engine::new(capacity), Scheduler::new(service.clone()));
        let out = Replay::new(replay.clone(), &mut corpus, engine, scheduler).run()?;
        let summary = metrics::summarize(capacity, &out);
        println!("{}", row(&summary));
        runs.push((summary, out.records));
    }
    let summaries = || runs.iter().map(|(summary, _)| summary);
    if let Some(path) = &args.json {
        let doc = json!({
            "traces": args.replay.traces,
            "config": {"replay": replay, "service": service},
            "plan": corpus.options(),
            "results": summaries().collect::<Vec<_>>(),
        });
        write(
            path,
            &serde_json::to_string_pretty(&doc).expect("serializable"),
        )?;
    }
    if let Some(path) = &args.csv {
        write(path, &metrics::csv(summaries()))?;
    }
    if let Some(path) = &args.requests {
        write(path, &requests_csv(&mut corpus, &runs)?)?;
    }
    Ok(())
}

fn requests_csv(
    corpus: &mut Corpus,
    runs: &[(Summary, Vec<RequestRecord>)],
) -> Result<String, String> {
    let mut text = String::from(
        "gpu_blocks,cpu_blocks,trace,conversation,turn,kind,issued_s,admitted_s,done_s,prompt_tokens,\
         output_tokens,gpu_tokens,cpu_tokens,computed_tokens,recomputed_tokens,ttft_ms,delay_ms\n",
    );
    for (summary, records) in runs {
        for r in records {
            let plan = corpus.plan(r.trace as usize)?;
            let kind = match r.kind {
                ConvKind::Root => "main",
                ConvKind::Subagent => "subagent",
                ConvKind::Flat => "flat",
            };
            writeln!(
                text,
                "{},{},{},{},{},{},{:.6},{:.6},{:.6},{},{},{},{},{},{},{:.3},{}",
                summary.gpu_blocks,
                summary.cpu_blocks,
                plan.trace_id,
                plan.convs[r.conv as usize].id,
                r.turn,
                kind,
                r.issued_ns as f64 / 1e9,
                r.admitted_ns as f64 / 1e9,
                r.done_ns as f64 / 1e9,
                r.prompt_tokens,
                r.output_tokens,
                r.sources.gpu,
                r.sources.cpu,
                r.sources.computed,
                r.recomputed,
                r.ttft_ns as f64 / 1e6,
                r.delay_ms.map_or(String::new(), |d| format!("{d:.3}")),
            )
            .expect("writing to a String");
        }
    }
    Ok(text)
}

fn header() -> String {
    format!(
        "{:>7} {:>7} {:>5} {:>10} {:>6} {:>6} {:>6} {:>18} {:>18} {:>10} {:>6} {:>6}",
        "gpu blk",
        "cpu blk",
        "reqs",
        "prompt",
        "gpu%",
        "cpu%",
        "comp%",
        "ttft p50/p90/p99",
        "resume p50/p90/p99",
        "restore GB",
        "stalls",
        "lanes"
    )
}

fn row(s: &Summary) -> String {
    let pct = |x: f64| format!("{:.1}", 100.0 * x);
    let ms = |p: &Percentiles| format!("{:.0}/{:.0}/{:.0}", p.p50, p.p90, p.p99);
    format!(
        "{:>7} {:>7} {:>5} {:>10} {:>6} {:>6} {:>6} {:>18} {:>18} {:>10.2} {:>6} {:>6}",
        s.gpu_blocks,
        s.cpu_blocks,
        s.requests,
        s.prompt_tokens,
        pct(s.shares.gpu),
        pct(s.shares.cpu),
        pct(s.shares.computed),
        ms(&s.ttft_ms),
        ms(&s.resume_ttft_ms),
        s.pcie_restored_bytes as f64 / 1e9,
        s.stalls,
        s.replay.lanes
    )
}

fn queue_study(args: QueueArgs) -> Result<(), String> {
    let base = ReplayConfig::default();
    let study = Study {
        capacity: args.capacity.one()?,
        replay: args.replay.config(base.concurrency, base.seed),
        service: args.service.service(QueueOrder::Arrival)?,
        plan: args.replay.plan_options(),
        traces: args.replay.traces,
        sessions: args.sessions,
        orders: args.orders,
        seeds: args.seeds,
    };
    let points = study.run(args.jobs.unwrap_or_else(|| {
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
    }))?;
    print!("{}", queue::markdown(&points));
    if let Some(path) = &args.csv {
        write(path, &queue::csv(&points))?;
    }
    Ok(())
}

fn replay_log(args: LogArgs) -> Result<(), String> {
    let capacity = args.capacity.one()?;
    let engine = Engine::new(capacity);
    let mut corpus = Corpus::open(&args.traces, PlanOptions::default())?;
    let out = if args.timed {
        let mut service = Service::default();
        if let Some(path) = &args.step_costs {
            service.steps = step_costs(path)?;
        }
        replay_log::replay_timed(&mut corpus, &args.log, engine, Scheduler::new(service))?
    } else {
        replay_log::replay(&mut corpus, &args.log, engine)?
    };
    let prompt = out.prompt_tokens.max(1) as f64;
    let pct = |x: u64, of: f64| 100.0 * x as f64 / of;
    println!(
        "{} GPU / {} CPU blocks",
        capacity.gpu_blocks, capacity.cpu_blocks
    );
    println!("profiling requests        {}", out.profiling_requests);
    println!(
        "prompt tokens             measured {}  corpus {}",
        out.measured_prompt_tokens, out.prompt_tokens
    );
    println!(
        "cached share              measured {:.2}%  simulated {:.2}% (GPU {:.2}%, CPU {:.2}%)",
        pct(
            out.measured_cached_tokens,
            out.measured_prompt_tokens.max(1) as f64
        ),
        pct(out.sources.gpu + out.sources.cpu, prompt),
        pct(out.sources.gpu, prompt),
        pct(out.sources.cpu, prompt)
    );
    println!(
        "mean |cached share error| {:.2}%",
        100.0 * out.mean_abs_cached_share_error
    );
    println!("stalls                    {}", out.stalls);
    if args.timed {
        let resumed = |f: &dyn Fn(&LoggedRequest) -> f64| {
            let values = out.requests.iter().filter(|r| !r.warmup && r.turn > 0);
            Percentiles::of(values.map(f).collect())
        };
        let measured = resumed(&|r| r.measured_ttft_ms);
        let simulated = resumed(&|r| r.ttft_ms.unwrap_or(f64::NAN));
        println!(
            "resume ttft p50/p90/p99   measured {:.0}/{:.0}/{:.0} ms  simulated {:.0}/{:.0}/{:.0} ms",
            measured.p50, measured.p90, measured.p99, simulated.p50, simulated.p90, simulated.p99
        );
    }
    if let Some(path) = &args.csv {
        write(path, &log_csv(&out.requests, args.timed))?;
    }
    Ok(())
}

/// One row per request of a replayed log, with its times to first token when it was `timed`.
fn log_csv(requests: &[LoggedRequest], timed: bool) -> String {
    let mut text = String::from(
        "conversation,turn,warmup,measured_prompt_tokens,measured_cached_tokens,prompt_tokens,output_tokens,gpu_tokens,\
         cpu_tokens,computed_tokens",
    );
    text.push_str(if timed {
        ",measured_ttft_ms,ttft_ms\n"
    } else {
        "\n"
    });
    for r in requests {
        write!(
            text,
            "{},{},{},{},{},{},{},{},{},{}",
            r.conversation,
            r.turn,
            r.warmup,
            r.measured_prompt_tokens,
            r.measured_cached_tokens,
            r.prompt_tokens,
            r.output_tokens,
            r.sources.gpu,
            r.sources.cpu,
            r.sources.computed
        )
        .expect("writing to a String");
        if timed {
            let ttft = r.ttft_ms.map_or(String::new(), |t| format!("{t:.3}"));
            write!(text, ",{:.3},{ttft}", r.measured_ttft_ms).expect("writing to a String");
        }
        text.push('\n');
    }
    text
}

fn aiperf_plan(args: PlanArgs) -> Result<(), String> {
    let opts = PlanOptions {
        think_cap_s: Some(args.think_cap),
    };
    let mut corpus = Corpus::open(&args.traces, opts)?;
    let n = args.limit.unwrap_or(corpus.len()).min(corpus.len());
    let plans = (0..n)
        .map(|i| corpus.plan(i))
        .collect::<Result<Vec<_>, _>>()?;
    let refs: Vec<&_> = plans.iter().map(|p| p.as_ref()).collect();
    let dump = reference::dump(
        &refs,
        args.concurrency,
        args.seed,
        args.start_min,
        args.start_max,
    );
    println!("{dump}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(["flatshare-sim"].iter().chain(args))
    }

    #[test]
    fn the_command_line_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn run_defaults_to_the_calibration_runs() {
        let Command::Run(args) = parse(&["run", "DATA"]).unwrap().command else {
            panic!("not the run command")
        };
        assert_eq!(
            args.replay.config(args.concurrency, args.seed),
            ReplayConfig::default()
        );
        assert_eq!(args.replay.plan_options(), PlanOptions::default());
        assert_eq!(args.service.service(args.queue), Ok(Service::default()));
        assert_eq!(args.capacity.each(), [TierCapacity::rtx_5060_ti(&KV)]);
    }

    #[test]
    fn the_cards_costs_come_from_its_files() {
        let testdata = |name: &str| format!("{}/testdata/{name}", env!("CARGO_MANIFEST_DIR"));
        let service = |args: &[&str]| {
            let all: Vec<&str> = ["run", "DATA"].iter().chain(args).copied().collect();
            let Command::Run(args) = parse(&all).unwrap().command else {
                panic!("not the run command")
            };
            args.service.service(args.queue)
        };
        let dir = std::env::temp_dir().join(format!("flatshare-sim-costs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (summary, steps) = (dir.join("summary.json"), dir.join("steps.json"));
        let fits = r#"{"fits": {"gpu": {"ms": 30.0, "us_per_token": 3.0},
            "cpu_over_gpu": {"ms": 9.0, "us_per_token": 12.0}}}"#;
        std::fs::write(&summary, fits).unwrap();
        let faster = StepCost {
            step_ms: 4.5,
            ..StepCost::rtx_5060_ti()
        };
        std::fs::write(&steps, json!(faster).to_string()).unwrap();
        let read = service(&[
            "--costs",
            summary.to_str().unwrap(),
            "--step-costs",
            steps.to_str().unwrap(),
            "--step-budget",
            "256",
            "--queue",
            "share:0.25",
        ])
        .unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!((read.restore.ms, read.restore.us_per_token), (9.0, 12.0));
        assert_eq!((read.steps, read.queue), (faster, QueueOrder::Share(0.25)));
        assert_eq!(read.budget.to_string(), "256");
        // A file that cannot be read, or that holds something else, is named.
        let e = service(&["--costs", "no-such-summary.json"]).unwrap_err();
        assert!(e.starts_with("no-such-summary.json: "), "{e}");
        let plan = testdata("aiperf-0.13.0-sub16.json");
        for option in ["--costs", "--step-costs"] {
            let e = service(&[option, &plan]).unwrap_err();
            assert!(e.starts_with(&format!("{plan}: ")), "{e}");
        }
    }

    #[test]
    fn a_command_that_runs_at_one_cpu_tier_size_refuses_several() {
        let Command::Queue(args) = parse(&["queue", "DATA", "--cpu-ratio", "2,4"])
            .unwrap()
            .command
        else {
            panic!("not the queue command")
        };
        assert_eq!(args.capacity.each().len(), 2);
        assert!(args.capacity.one().is_err());
        // No CPU tier is a ratio of 0.
        let Command::ReplayLog(args) = parse(&["replay-log", "DATA", "LOG", "--cpu-ratio", "0"])
            .unwrap()
            .command
        else {
            panic!("not the replay-log command")
        };
        assert_eq!(args.capacity.one().unwrap().cpu_blocks, 0);
        // Step times are for the timed replay.
        assert!(parse(&["replay-log", "DATA", "LOG", "--step-costs", "S"]).is_err());
        assert!(parse(&["replay-log", "DATA", "LOG", "--timed", "--step-costs", "S"]).is_ok());
    }

    #[test]
    fn values_that_describe_no_run_are_refused_by_their_option() {
        // Each would write a table of nothing (no lanes, no profiling window, no sessions), of NaNs, or of a CPU tier
        // silently dropped. A negative value comes after `=`, as `--duration -5` would be read as an option of its own.
        for (args, option) in [
            (&["run", "DATA", "--concurrency", "0"][..], "--concurrency"),
            (&["run", "DATA", "--duration", "0"], "--duration"),
            (&["run", "DATA", "--duration=-5"], "--duration"),
            (&["run", "DATA", "--duration", "nan"], "--duration"),
            (&["run", "DATA", "--duration", "inf"], "--duration"),
            (&["run", "DATA", "--grace=-1"], "--grace"),
            (&["run", "DATA", "--think-cap=-1"], "--think-cap"),
            (&["run", "DATA", "--idle-cap=-1"], "--idle-cap"),
            (&["run", "DATA", "--start-min", "1.5"], "--start-min"),
            (&["run", "DATA", "--start-max=-0.1"], "--start-max"),
            (&["run", "DATA", "--pool-tokens", "0"], "--pool-tokens"),
            (&["run", "DATA", "--cpu-ratio", "4,-1"], "--cpu-ratio"),
            (&["run", "DATA", "--cpu-gib=-1"], "--cpu-gib"),
            (&["run", "DATA", "--step-budget", "0"], "--step-budget"),
            (&["run", "DATA", "--queue", "share:2"], "--queue"),
            (&["queue", "DATA", "--sessions", "0,8"], "--sessions"),
            (&["queue", "DATA", "--orders", "arrival,share"], "--orders"),
            (&["queue", "DATA", "--jobs", "0"], "--jobs"),
        ] {
            let err = parse(args)
                .err()
                .unwrap_or_else(|| panic!("{args:?} was taken"));
            assert_eq!(
                err.kind(),
                clap::error::ErrorKind::ValueValidation,
                "{args:?}"
            );
            assert!(err.to_string().contains(option), "{args:?}: {err}");
        }
        // The edges stay: 0 for no cap, no grace and no CPU tier, a start at the trace's first request.
        for args in [
            &[
                "run",
                "DATA",
                "--think-cap",
                "0",
                "--idle-cap",
                "0",
                "--grace",
                "0",
            ][..],
            &[
                "run",
                "DATA",
                "--start-min",
                "0",
                "--start-max",
                "0",
                "--cpu-ratio",
                "0",
            ],
            &["run", "DATA", "--cpu-gib", "0", "--start-max", "1"],
            &["aiperf-plan", "DATA", "--think-cap", "0"],
        ] {
            assert!(parse(args).is_ok(), "{args:?}");
        }
    }
}
