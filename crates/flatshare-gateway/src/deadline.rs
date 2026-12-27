//! A request's deadlines, from its class's `[classes.<class>]` table: one for each phase it waits through, and two
//! counted from its receipt, its first content's and its total's, which a second attempt does not move. Every wait is
//! bounded by the earliest deadline that applies to it, and the one that passes first is the request's outcome.

use std::time::{Duration, Instant};

use flatshare_proto::SloClass;
use http::StatusCode;

use crate::answer::Answer;
use crate::config::ClassConfig;
use crate::types::{Outcome, labels};

labels! {
    /// Which deadline passed, by the configuration key that sets it.
    pub(crate) enum Timeout {
        /// The body, from the receipt of the headers.
        Upload = "upload_timeout_s",
        /// A wait at the admission point, or for a covering node.
        Queue = "queue_timeout_s",
        /// An attempt's wait for the response headers.
        Headers = "headers_timeout_s",
        /// The first body frame, from the receipt.
        FirstContent = "first_content_timeout_s",
        /// The wait between two body frames.
        Idle = "idle_timeout_s",
        /// The whole request, from its receipt to its response's end.
        Total = "total_timeout_s",
    }
}

/// What a request without a response waited for when a deadline passed, which decides its answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Upload,
    /// To be admitted: the engine never saw the request, or only an attempt that was dropped.
    Queue,
    Upstream,
}

/// A request's deadlines.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Deadlines {
    class: SloClass,
    received: Instant,
    /// By [`Timeout`].
    limits: [Duration; Timeout::LABELS.len()],
}

impl Deadlines {
    /// The deadlines of a request of `class` received at `received`.
    pub fn new(class: SloClass, config: &ClassConfig, received: Instant) -> Self {
        Self {
            class,
            received,
            limits: [
                config.upload_timeout,
                config.queue_timeout,
                config.headers_timeout,
                config.first_content_timeout,
                config.idle_timeout,
                config.total_timeout,
            ],
        }
    }

    /// The deadline of the body's last byte.
    pub fn upload(&self) -> (Instant, Timeout) {
        self.earliest([self.after_receipt(Timeout::Upload)])
    }

    /// The deadline of a wait to be admitted that begins `now`.
    pub fn queue(&self, now: Instant) -> (Instant, Timeout) {
        self.earliest([
            self.after(now, Timeout::Queue),
            self.after_receipt(Timeout::FirstContent),
        ])
    }

    /// The deadline of the response headers of an attempt sent `now`.
    pub fn headers(&self, now: Instant) -> (Instant, Timeout) {
        self.earliest([
            self.after(now, Timeout::Headers),
            self.after_receipt(Timeout::FirstContent),
        ])
    }

    /// The deadline of the first body frame, whatever the attempt.
    pub fn first_frame(&self) -> (Instant, Timeout) {
        self.earliest([self.after_receipt(Timeout::FirstContent)])
    }

    /// The deadline of the body frame after one that arrived at `last`.
    pub fn next_frame(&self, last: Instant) -> (Instant, Timeout) {
        self.earliest([self.after(last, Timeout::Idle)])
    }

    /// The deadline of the whole request.
    pub fn total(&self) -> (Instant, Timeout) {
        self.after_receipt(Timeout::Total)
    }

    fn after_receipt(&self, timeout: Timeout) -> (Instant, Timeout) {
        self.after(self.received, timeout)
    }

    fn after(&self, start: Instant, timeout: Timeout) -> (Instant, Timeout) {
        (start + self.limits[timeout as usize], timeout)
    }

    /// The earliest of `deadlines` and the total, the first of equal ones.
    fn earliest<const N: usize>(&self, deadlines: [(Instant, Timeout); N]) -> (Instant, Timeout) {
        deadlines
            .into_iter()
            .rev()
            .fold(self.total(), |a, b| if b.0 <= a.0 { b } else { a })
    }

    /// Why `timeout` ended the request.
    pub fn message(&self, timeout: Timeout) -> String {
        let what = match timeout {
            Timeout::Upload => "the request body did not arrive",
            Timeout::Queue => "the request was not admitted",
            Timeout::Headers => "the upstream sent no response headers",
            Timeout::FirstContent => "the upstream sent no first content",
            Timeout::Idle => "the upstream sent nothing more",
            Timeout::Total => "the request did not end",
        };
        let (class, key) = (self.class, timeout.as_str());
        let limit = self.limits[timeout as usize].as_secs_f64();
        format!("{what} within classes.{class}.{key} ({limit} s)")
    }

    /// The answer to a request whose `timeout` passed before any response began, by the `phase` it was in.
    pub fn answer(&self, phase: Phase, timeout: Timeout) -> Answer {
        let message = self.message(timeout);
        let outcome = Outcome::timeout(timeout);
        let (status, code) = match phase {
            Phase::Upload => (StatusCode::REQUEST_TIMEOUT, "upload_timeout"),
            Phase::Queue => return Answer::unavailable("queue_timeout", outcome, message),
            Phase::Upstream => (StatusCode::GATEWAY_TIMEOUT, "upstream_timeout"),
        };
        Answer {
            outcome,
            ..Answer::new(status, code, message)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> ClassConfig {
        ClassConfig {
            upload_timeout: Duration::from_secs(5),
            queue_timeout: Duration::from_secs(10),
            headers_timeout: Duration::from_secs(20),
            first_content_timeout: Duration::from_secs(30),
            idle_timeout: Duration::from_secs(4),
            total_timeout: Duration::from_secs(60),
            ..ClassConfig::defaults(SloClass::Background)
        }
    }

    #[test]
    fn each_wait_is_bounded_by_the_earliest_deadline_that_applies() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let d = Deadlines::new(SloClass::Background, &config(), t0);
        assert_eq!(d.upload(), (at(5), Timeout::Upload));
        assert_eq!(d.queue(at(1)), (at(11), Timeout::Queue));
        // A request sent at 1 s waits for its headers to 21 s; one sent again at 15 s, to its first content's 30 s.
        assert_eq!(d.headers(at(1)), (at(21), Timeout::Headers));
        assert_eq!(d.headers(at(15)), (at(30), Timeout::FirstContent));
        // A wait at the admission point that begins late is cut by the request's own deadlines.
        assert_eq!(d.queue(at(25)), (at(30), Timeout::FirstContent));
        assert_eq!(d.first_frame(), (at(30), Timeout::FirstContent));
        assert_eq!(d.next_frame(at(40)), (at(44), Timeout::Idle));
        assert_eq!(d.next_frame(at(58)), (at(60), Timeout::Total));
        // A total shorter than a phase's bound cuts that phase.
        let short = ClassConfig {
            total_timeout: Duration::from_secs(3),
            ..config()
        };
        let d = Deadlines::new(SloClass::Realtime, &short, t0);
        assert_eq!(d.upload(), (at(3), Timeout::Total));
        assert_eq!(d.first_frame(), (at(3), Timeout::Total));
        assert_eq!(
            d.message(Timeout::Total),
            "the request did not end within classes.realtime.total_timeout_s (3 s)"
        );
    }
}
