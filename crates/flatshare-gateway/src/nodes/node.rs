//! One GPU node: its engine and speech servers, and its health as a whole pipeline.
//!
//! A node is judged every `health_interval_s`, and at once when its engine's state or readiness changes: its engine
//! must be serving ([`crate::canary`]) and ready ([`crate::upstream`]), and its STT and TTS servers must answer
//! `/health` within `health_timeout_s`. It starts unknown and is healthy after its first passed check;
//! `unhealthy_after` failed checks in a row make it unhealthy, and `healthy_after` passed ones healthy again.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use flatshare_proto::SloClass;
use prometheus_client::metrics::gauge::Gauge;
use serde::{Deserialize, Serialize};
use tokio::time::MissedTickBehavior;

use super::metrics::{COMPONENTS, Series};
use crate::config::{EngineConfig, NodeConfig, Placement, UpstreamAddr};
use crate::engine::Engine;
use crate::metrics::ByClass;
use crate::types::EngineState;
use crate::upstream::Upstream;

/// A node's verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Verdict {
    /// No check has passed yet, nor have `unhealthy_after` failed.
    Unknown,
    Healthy,
    Unhealthy,
}

/// A node's checks so far.
#[derive(Debug)]
struct Judged {
    verdict: Verdict,
    /// The failed and the passed checks in a row.
    failures: u32,
    passes: u32,
    /// The components' last checks, in [`COMPONENTS`] order.
    last: [bool; COMPONENTS.len()],
}

/// One GPU node.
#[derive(Debug)]
pub(crate) struct Node {
    /// Its place in the configuration.
    pub index: usize,
    pub name: Arc<str>,
    pub config: NodeConfig,
    pub engine: Arc<Engine>,
    pub stt: Option<Upstream>,
    pub tts: Option<Upstream>,
    judged: Mutex<Judged>,
    /// Whether its verdict is healthy, for the request path.
    healthy: AtomicBool,
    /// Its requests in flight.
    in_flight: ByClass<AtomicU32>,
    /// Its interactive and background requests in flight, which the failover's bound counts.
    agents: AtomicU32,
    pub series: Series,
}

impl Node {
    /// The node, its engine, and the task that judges it.
    pub fn start(
        index: usize,
        config: &NodeConfig,
        placement: Placement,
        engine: EngineConfig,
        series: Series,
    ) -> Arc<Self> {
        let name: Arc<str> = config.name.as_str().into();
        let speech = |addr: &Option<UpstreamAddr>| {
            let name = Some(Arc::clone(&name));
            Some(Upstream::new(
                addr.clone()?,
                engine.idle_timeout,
                Gauge::default(),
                name,
            ))
        };
        let node = Arc::new(Self {
            index,
            engine: Engine::start(
                config.upstream.clone(),
                engine,
                series.engine.clone(),
                Some(Arc::clone(&name)),
            ),
            stt: speech(&config.stt),
            tts: speech(&config.tts),
            name: Arc::clone(&name),
            config: config.clone(),
            judged: Mutex::new(Judged {
                verdict: Verdict::Unknown,
                failures: 0,
                passes: 0,
                last: [false; COMPONENTS.len()],
            }),
            healthy: AtomicBool::new(false),
            in_flight: Default::default(),
            agents: AtomicU32::new(0),
            series,
        });
        node.series.draining.set(i64::from(node.config.draining));
        tokio::spawn(watch(Arc::downgrade(&node), placement));
        node
    }

    /// Whether its requests go to it: it is healthy and its engine ready. One whose engine a request found broken is
    /// passed over at once, before it has failed enough checks to be unhealthy.
    pub fn available(&self) -> bool {
        self.healthy.load(Ordering::Acquire) && self.engine.upstream.ready()
    }

    /// Whether it has the role that sessions of `class` need.
    pub fn takes(&self, class: SloClass) -> bool {
        match class {
            SloClass::Realtime => self.config.realtime,
            SloClass::Interactive | SloClass::Background => self.config.background,
        }
    }

    /// Whether a new session of `class` may be placed on it.
    pub fn takes_new(&self, class: SloClass) -> bool {
        self.takes(class) && self.available() && !self.config.draining
    }

    /// Whether a session of `class` placed on it stays: while it is available, and, while it drains, a call alone.
    pub fn keeps(&self, class: SloClass) -> bool {
        self.available() && (class == SloClass::Realtime || !self.config.draining)
    }

    pub fn verdict(&self) -> Verdict {
        self.lock().verdict
    }

    /// Its requests in flight, of every class.
    pub fn in_flight(&self) -> u32 {
        self.in_flight
            .iter()
            .map(|n| n.load(Ordering::Relaxed))
            .sum()
    }

    /// A request of `class` began on it.
    pub fn began(&self, class: SloClass) {
        self.in_flight[class as usize].fetch_add(1, Ordering::Relaxed);
        self.series.in_flight[class as usize].inc();
    }

    /// A request of `class` ended on it.
    pub fn ended(&self, class: SloClass) {
        self.in_flight[class as usize].fetch_sub(1, Ordering::Relaxed);
        self.series.in_flight[class as usize].dec();
    }

    /// Takes a place among its agents' requests in flight, if fewer than `limit` have one.
    pub fn take_agent_place(&self, limit: u32) -> bool {
        self.agents
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < limit).then_some(n + 1)
            })
            .is_ok()
    }

    pub fn free_agent_place(&self) {
        self.agents.fetch_sub(1, Ordering::AcqRel);
    }

    /// Judges the node by a check of its components.
    pub fn judge(&self, checks: [bool; COMPONENTS.len()], placement: &Placement) {
        for (gauge, passed) in self.series.components.iter().zip(checks) {
            gauge.set(i64::from(passed));
        }
        let mut judged = self.lock();
        judged.last = checks;
        let before = judged.verdict;
        judged.record(checks == [true; COMPONENTS.len()], placement);
        let after = judged.verdict;
        self.show(after);
        drop(judged);
        match after {
            after if after == before => {}
            Verdict::Healthy => tracing::info!(node = &*self.name, "the node is healthy"),
            Verdict::Unhealthy => {
                let checks = COMPONENTS.iter().zip(checks);
                let failed: Vec<&str> = checks.filter_map(|(c, ok)| (!ok).then_some(*c)).collect();
                tracing::warn!(
                    node = &*self.name,
                    failed = ?failed,
                    "the node is unhealthy: it takes no new sessions, and its sessions move by their next request"
                );
            }
            Verdict::Unknown => {}
        }
    }

    /// Takes over the verdict of a reload's predecessor, unless the node has been judged already.
    pub fn inherit(&self, verdict: Verdict) {
        let mut judged = self.lock();
        if judged.verdict == Verdict::Unknown {
            judged.verdict = verdict;
            self.show(verdict);
        }
    }

    fn show(&self, verdict: Verdict) {
        let healthy = verdict == Verdict::Healthy;
        self.healthy.store(healthy, Ordering::Release);
        self.series.healthy.set(i64::from(healthy));
    }

    /// Checks its components, in [`COMPONENTS`] order; a node without a speech server has nothing to check there.
    async fn check(&self, timeout: Duration) -> [bool; COMPONENTS.len()] {
        async fn answers(speech: &Option<Upstream>, timeout: Duration) -> bool {
            match speech {
                Some(speech) => speech.healthy(timeout).await,
                None => true,
            }
        }
        // `Drained` says that this gateway stops, not that the engine fails: its calls in flight may still need the node.
        let state = self.engine.health.state();
        let serving = matches!(state, EngineState::Serving | EngineState::Drained);
        let engine = serving && self.engine.upstream.ready();
        let (stt, tts) = tokio::join!(answers(&self.stt, timeout), answers(&self.tts, timeout));
        [engine, stt, tts]
    }

    /// Its entry in `GET /nodes`, with the `sessions` placed on it and whether it is `covering`.
    pub fn describe(&self, sessions: ByClass<u32>, covering: bool) -> serde_json::Value {
        let judged = self.lock();
        let [engine, stt, tts] = judged.last;
        let speech = |speech: &Option<Upstream>, check: bool| {
            let address = speech.as_ref()?.addr().to_string();
            Some(serde_json::json!({"address": address, "check": check}))
        };
        let roles = [
            ("realtime", self.config.realtime),
            ("background", self.config.background),
        ];
        let roles = roles
            .iter()
            .filter(|(_, takes)| *takes)
            .map(|(role, _)| *role);
        let by_class = |[realtime, interactive, background]: ByClass<u32>| {
            serde_json::json!({
                "realtime": realtime, "interactive": interactive, "background": background,
            })
        };
        let in_flight = self.in_flight.each_ref().map(|n| n.load(Ordering::Relaxed));
        let empty = sessions == [0; 3] && in_flight == [0; 3];
        serde_json::json!({
            "name": &*self.name,
            "roles": roles.collect::<Vec<_>>(),
            "verdict": judged.verdict,
            "available": self.available(),
            "engine": {
                "address": self.engine.upstream.addr().to_string(),
                "state": self.engine.health.state().as_str(),
                "ready": self.engine.upstream.ready(),
                "check": engine,
            },
            "stt": speech(&self.stt, stt),
            "tts": speech(&self.tts, tts),
            "max_calls": self.config.max_calls,
            "max_agents": self.config.max_agents,
            "covering": covering,
            "draining": self.config.draining,
            "drained": self.config.draining && empty,
            "sessions": by_class(sessions),
            "in_flight": by_class(in_flight),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Judged> {
        self.judged.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Judged {
    /// Records a check, which may change the verdict.
    fn record(&mut self, passed: bool, placement: &Placement) {
        if passed {
            self.failures = 0;
            self.passes = self.passes.saturating_add(1);
        } else {
            self.passes = 0;
            self.failures = self.failures.saturating_add(1);
        }
        self.verdict = match self.verdict {
            Verdict::Unknown if passed => Verdict::Healthy,
            Verdict::Unknown | Verdict::Healthy
                if self.failures >= placement.unhealthy_after.get() =>
            {
                Verdict::Unhealthy
            }
            Verdict::Unhealthy if self.passes >= placement.healthy_after.get() => Verdict::Healthy,
            verdict => verdict,
        };
    }
}

/// Judges a node every `health_interval_s`, and at once when its engine's state or readiness changes, until it is
/// gone.
async fn watch(node: Weak<Node>, placement: Placement) {
    let Some(changed) = node.upgrade().map(|node| Arc::clone(&node.engine.changed)) else {
        return;
    };
    let mut ticks = tokio::time::interval(placement.health_interval);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = ticks.tick() => {}
            () = changed.notified() => {}
        }
        let Some(node) = node.upgrade() else {
            return;
        };
        let checks = node.check(placement.health_timeout).await;
        node.judge(checks, &placement);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_node_is_unhealthy_after_n_failures_and_healthy_again_after_m_passes() {
        use Verdict::*;
        let placement = Placement {
            unhealthy_after: 3.try_into().unwrap(),
            healthy_after: 2.try_into().unwrap(),
            ..Placement::default()
        };
        let mut judged = Judged {
            verdict: Unknown,
            failures: 0,
            passes: 0,
            last: [false; 3],
        };
        for (check, (passed, verdict)) in [
            // Failures short of unhealthy_after leave it unknown, and its first pass makes it healthy.
            (false, Unknown),
            (false, Unknown),
            (true, Healthy),
            // Two failures and a pass: still healthy; three in a row: unhealthy.
            (false, Healthy),
            (false, Healthy),
            (true, Healthy),
            (false, Healthy),
            (false, Healthy),
            (false, Unhealthy),
            // One pass is not enough, and a failure starts the count again.
            (true, Unhealthy),
            (false, Unhealthy),
            (true, Unhealthy),
            (true, Healthy),
        ]
        .into_iter()
        .enumerate()
        {
            judged.record(passed, &placement);
            assert_eq!(judged.verdict, verdict, "check {check}");
        }
    }
}
