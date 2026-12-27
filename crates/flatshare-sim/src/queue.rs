//! The queue study: the same replay under each [`QueueOrder`], from a load the card holds to one it does not.
//!
//! Arrival order over an LRU tier recomputes nearly everything once the sessions' contexts exceed it. The least prefill
//! left first keeps the cached sessions running, and what protects a request that keeps losing decides the rest: with
//! nothing it can wait for the whole run, with a deadline the queue is back in arrival order as soon as every wait is
//! past it, and with a share of the prefill neither happens.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use flatshare_core::TierCapacity;

use crate::aiperf::PlanOptions;
use crate::corpus::Corpus;
use crate::engine::Engine;
use crate::metrics::{self, Summary};
use crate::replay::{Replay, ReplayConfig};
use crate::scheduler::{QueueOrder, Scheduler, Service};

/// A study: one replay at each session count, order and seed, everything else held.
#[derive(Clone, Debug)]
pub struct Study {
    pub traces: PathBuf,
    pub plan: PlanOptions,
    pub capacity: TierCapacity,
    /// The replay, whose concurrency and seed give way to `sessions` and `seeds`.
    pub replay: ReplayConfig,
    /// The step loop, whose queue gives way to `orders`.
    pub service: Service,
    pub sessions: Vec<usize>,
    pub orders: Vec<QueueOrder>,
    pub seeds: Vec<u64>,
}

/// One run of a study: `order` at `sessions` and `seed`.
#[derive(Clone, Debug)]
pub struct Point {
    pub sessions: usize,
    pub order: QueueOrder,
    pub seed: u64,
    /// Prompt tokens of the completed requests a second of the profiling phase.
    pub served_per_s: f64,
    pub summary: Summary,
}

impl Study {
    /// Runs the study on `jobs` threads. The points are in the order of the session counts, then the orders, then the
    /// seeds.
    pub fn run(&self, jobs: usize) -> Result<Vec<Point>, String> {
        let mut runs = Vec::new();
        for &sessions in &self.sessions {
            for &order in &self.orders {
                runs.extend(self.seeds.iter().map(|&seed| (sessions, order, seed)));
            }
        }
        let next = AtomicUsize::new(0);
        // Each thread opens the traces itself and takes the next run until none is left.
        let worker = || -> Result<Vec<(usize, Point)>, String> {
            let mut corpus = Corpus::open(&self.traces, self.plan)?;
            let mut done = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(sessions, order, seed)) = runs.get(i) else {
                    return Ok(done);
                };
                done.push((i, self.point(&mut corpus, sessions, order, seed)?));
            }
        };
        let mut points = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..jobs.clamp(1, runs.len().max(1)))
                .map(|_| scope.spawn(worker))
                .collect();
            let mut points = Vec::with_capacity(runs.len());
            for thread in threads {
                points.extend(thread.join().expect("a run panicked")?);
            }
            Ok::<_, String>(points)
        })?;
        points.sort_by_key(|&(i, _)| i);
        Ok(points.into_iter().map(|(_, point)| point).collect())
    }

    fn point(
        &self,
        corpus: &mut Corpus,
        sessions: usize,
        order: QueueOrder,
        seed: u64,
    ) -> Result<Point, String> {
        let replay = ReplayConfig {
            concurrency: sessions,
            seed,
            ..self.replay.clone()
        };
        let service = Service {
            queue: order,
            ..self.service.clone()
        };
        let engine = Engine::new(self.capacity);
        let run = Replay::new(replay, corpus, engine, Scheduler::new(service)).run()?;
        let summary = metrics::summarize(self.capacity, &run);
        Ok(Point {
            sessions,
            order,
            seed,
            served_per_s: summary.prompt_tokens as f64 / self.replay.duration_s,
            summary,
        })
    }
}

/// One row per run.
pub fn csv(points: &[Point]) -> String {
    let mut text = String::from(
        "sessions,order,seed,requests,prompt_tokens_per_s,computed_share,ttft_mean_s,ttft_p50_s,ttft_p90_s,ttft_p99_s,\
         ttft_max_s\n",
    );
    for p in points {
        let (s, t) = (&p.summary, &p.summary.ttft_ms);
        writeln!(
            text,
            "{},{},{},{},{:.0},{:.4},{:.2},{:.2},{:.2},{:.2},{:.2}",
            p.sessions,
            p.order,
            p.seed,
            s.requests,
            p.served_per_s,
            s.shares.computed,
            t.mean / 1e3,
            t.p50 / 1e3,
            t.p90 / 1e3,
            t.p99 / 1e3,
            t.max / 1e3,
        )
        .expect("writing to a String");
    }
    text
}

/// One row per session count and order: the mean over the seeds, and the longest wait of any.
pub fn markdown(points: &[Point]) -> String {
    let mut text = String::from(
        "| Sessions | Order | Prompt tokens/s | Computed | TTFT mean | p50 | p90 | Longest |\n\
         |---:|---|---:|---:|---:|---:|---:|---:|\n",
    );
    for runs in points.chunk_by(|a, b| (a.sessions, a.order) == (b.sessions, b.order)) {
        let mean = |f: &dyn Fn(&Point) -> f64| runs.iter().map(f).sum::<f64>() / runs.len() as f64;
        let longest = runs
            .iter()
            .map(|p| p.summary.ttft_ms.max)
            .fold(0.0, f64::max);
        writeln!(
            text,
            "| {} | {} | {} | {:.1}% | {:.1} s | {:.1} s | {:.1} s | {:.0} s |",
            runs[0].sessions,
            runs[0].order,
            thousands(mean(&|p| p.served_per_s).round() as u64),
            100.0 * mean(&|p| p.summary.shares.computed),
            mean(&|p| p.summary.ttft_ms.mean) / 1e3,
            mean(&|p| p.summary.ttft_ms.p50) / 1e3,
            mean(&|p| p.summary.ttft_ms.p90) / 1e3,
            longest / 1e3,
        )
        .expect("writing to a String");
    }
    text
}

/// `n` with thousands separators.
fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::Percentiles;

    #[test]
    fn a_row_is_the_mean_of_its_seeds_and_their_longest_wait() {
        let point = |sessions, order, seed, served_per_s, max| Point {
            sessions,
            order,
            seed,
            served_per_s,
            summary: Summary {
                ttft_ms: Percentiles {
                    max,
                    ..Percentiles::default()
                },
                ..Summary::default()
            },
        };
        let share = QueueOrder::Share(0.25);
        let points = [
            point(24, QueueOrder::Arrival, 1, 1_000.0, 90e3),
            point(24, share, 1, 2_000.0, 80e3),
            point(24, share, 2, 4_000.0, 70e3),
        ];
        let table = markdown(&points);
        let rows: Vec<_> = table.lines().skip(2).collect();
        assert_eq!(rows.len(), 2);
        assert!(
            rows[1].starts_with("| 24 | share:0.25 | 3,000 |"),
            "{table}"
        );
        assert!(rows[1].ends_with("| 80 s |"), "{table}");
        assert_eq!(csv(&points).lines().count(), 4);
    }

    #[test]
    fn thousands_are_separated() {
        let numbers = [0, 999, 1_000, 1_234_567].map(thousands);
        assert_eq!(numbers, ["0", "999", "1,000", "1,234,567"]);
    }
}
