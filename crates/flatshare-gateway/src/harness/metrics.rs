//! The harness's metric families: the admission point's, and the lifecycle policy's under it. A gateway without an
//! admission point exports none of them, so a scraper reads them as absent, not zero.

use std::sync::atomic::AtomicU64;
use std::time::Duration;

use flatshare_core::admission::Deferral;
use flatshare_proto::SloClass;
use http::StatusCode;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::metrics::histogram::Histogram;
use prometheus_client::registry::Registry;

use super::realtime::Phase;
use crate::answer::Answer;
use crate::metrics::{
    ByClass, GaugeGuard, by_class, by_class_and, latency, register, register_seconds, series,
};
use crate::types::{Outcome, labels};

labels! {
    /// Why the admission point refused a request.
    pub(crate) enum Refusal {
        /// Its class's queue was full (429).
        QueueFull = "queue_full",
        /// The queues held `max_queued` requests in all (429).
        Queued = "max_queued",
        /// It waited `queue_timeout_s` without being admitted (503).
        Timeout = "timeout",
        /// The gateway handed its sockets to a successor before admitting it (503): it is to be sent again.
        Draining = "draining",
    }
}

impl Refusal {
    /// The answer to a request of `class` that was refused.
    pub fn answer(self, class: SloClass) -> Answer {
        let (code, outcome, message) = match self {
            Self::QueueFull => (
                "queue_full",
                Outcome::RefusedQueue,
                format!("the admission queue of {class} requests is full"),
            ),
            Self::Queued => (
                "queue_full",
                Outcome::RefusedQueue,
                "the admission point holds max_queued requests waiting".into(),
            ),
            Self::Timeout => (
                "queue_timeout",
                Outcome::TimeoutQueue,
                format!("the {class} request was not admitted within queue_timeout_s"),
            ),
            Self::Draining => (
                "draining",
                Outcome::Drained,
                "the gateway handed its sockets to a successor before admitting the request; send it again".into(),
            ),
        };
        let mut answer = Answer::unavailable(code, outcome, message);
        if outcome == Outcome::RefusedQueue {
            answer.status = StatusCode::TOO_MANY_REQUESTS;
        }
        answer
    }
}

/// The admission point's series.
#[derive(Debug)]
pub(crate) struct Metrics {
    admitted: ByClass<Counter>,
    waiting: ByClass<Gauge>,
    wait: ByClass<Histogram>,
    refused: ByClass<[Counter; Refusal::LABELS.len()]>,
    resubmits: ByClass<Counter>,
    discarded_tokens: ByClass<Counter>,
}

/// The lifecycle policy's series.
#[derive(Clone, Debug)]
pub(crate) struct LifecycleMetrics {
    /// By [`Deferral`].
    pub deferred: [Counter; Deferral::ALL.len()],
    pub deferral: [Histogram; Deferral::ALL.len()],
    /// By whether the request was oversize.
    pub aged: [Counter; 2],
    pub degraded: Counter,
    pub false_alarms: Counter,
    pub false_alarm_token_seconds: Counter<f64, AtomicU64>,
    /// By [`Phase`].
    pub realtime_sessions: [Gauge; Phase::LABELS.len()],
    /// By [`Phase`], without `Idle`, which never times out.
    pub state_timeouts: [Counter; Phase::LABELS.len() - 1],
}

/// Registers every family an admission point can have.
#[cfg(test)]
pub(crate) fn register_every_family(r: &mut Registry) {
    Metrics::new(r);
    LifecycleMetrics::new(r);
}

impl Metrics {
    /// Registers the families in `r`, in the order of the exposition.
    pub fn new(r: &mut Registry) -> Self {
        Self {
            admitted: by_class(&register(
                r,
                "admission_admitted",
                "Requests the admission point let go upstream, by class",
            )),
            waiting: by_class(&register(
                r,
                "admission_waiting",
                "Requests waiting at the admission point",
            )),
            wait: by_class(&register_seconds(
                r,
                "admission_wait",
                "Time from reaching the admission point to being admitted",
                Family::new_with_constructor(latency),
            )),
            refused: by_class_and(
                &register(
                    r,
                    "admission_refused",
                    "Requests the admission point refused, by class and reason",
                ),
                "reason",
                Refusal::LABELS,
            ),
            resubmits: by_class(&register(
                r,
                "admission_resubmits",
                "Requests sent upstream again after a preemption dropped their attempt",
            )),
            discarded_tokens: by_class(&register(
                r,
                "admission_discarded_tokens",
                "Estimated prompt tokens of the upstream attempts preemptions dropped: at most the prefill they \
                 discarded",
            )),
        }
    }

    /// Counts a request as waiting until the returned guard drops.
    pub fn waiting(&self, class: SloClass) -> GaugeGuard {
        GaugeGuard::new(&self.waiting[class as usize])
    }

    /// A request was admitted after waiting `wait`.
    pub fn admitted(&self, class: SloClass, wait: Duration) {
        self.admitted[class as usize].inc();
        self.wait[class as usize].observe(wait.as_secs_f64());
    }

    /// A preemption dropped an upstream attempt of `tokens` estimated prompt tokens.
    pub fn preempted(&self, class: SloClass, tokens: u64) {
        self.discarded_tokens[class as usize].inc_by(tokens);
    }

    /// A preempted request was sent upstream again.
    pub fn resubmitted(&self, class: SloClass) {
        self.resubmits[class as usize].inc();
    }

    pub fn refused(&self, class: SloClass, reason: Refusal) {
        self.refused[class as usize][reason as usize].inc();
    }
}

impl LifecycleMetrics {
    /// Registers the families in `r`, after the admission point's.
    pub fn new(r: &mut Registry) -> Self {
        let reasons = Deferral::ALL.map(Deferral::as_str);
        let [_idle, timed @ ..] = Phase::LABELS;
        Self {
            deferred: series(
                &register(
                    r,
                    "admission_deferred",
                    "Background requests the lifecycle policy deferred, by what held them back when they arrived: \
                     the headroom of the armed realtime sessions, or the critical window's prefill budget",
                ),
                "reason",
                reasons,
            ),
            deferral: series(
                &register_seconds(
                    r,
                    "admission_deferral",
                    "Time from arrival to admission of the background requests the lifecycle policy deferred, by \
                     what held them back when they arrived",
                    Family::new_with_constructor(latency),
                ),
                "reason",
                reasons,
            ),
            aged: series(
                &register(
                    r,
                    "admission_aged",
                    "Deferred requests admitted regardless after max_defer_s; oversize: their estimate alone was \
                     over what the headroom leaves background requests",
                ),
                "oversize",
                ["false", "true"],
            ),
            degraded: register(
                r,
                "admission_degraded",
                "Realtime requests whose reply the lifecycle policy capped, because the background requests in \
                 flight left less than one turn's headroom free",
            ),
            false_alarms: register(
                r,
                "admission_false_alarms",
                "Headroom armings that no realtime request of their session followed: the session left the armed \
                 states, timed out or closed first",
            ),
            false_alarm_token_seconds: register(
                r,
                "admission_false_alarm_token_seconds",
                "Estimated background tokens the headroom held back during false alarms, times how long",
            ),
            realtime_sessions: series(
                &register(
                    r,
                    "realtime_sessions",
                    "Realtime sessions the lifecycle policy follows, by the state of their turn",
                ),
                "state",
                Phase::LABELS,
            ),
            state_timeouts: series(
                &register(
                    r,
                    "realtime_state_timeouts",
                    "Realtime sessions that stayed in a state of their turn for state_timeout_s without an event, by \
                     the state: a lost or missing event",
                ),
                "state",
                timed,
            ),
        }
    }

    /// A headroom arming ended with no realtime request, having held back `token_seconds` of background work.
    pub fn false_alarm(&self, token_seconds: f64) {
        self.false_alarms.inc();
        self.false_alarm_token_seconds
            .inc_by(token_seconds.max(0.0));
    }

    /// A realtime session's `phase`, any but `Idle`, timed out.
    pub fn state_timeout(&self, phase: Phase) {
        self.state_timeouts[phase as usize - 1].inc();
    }
}
