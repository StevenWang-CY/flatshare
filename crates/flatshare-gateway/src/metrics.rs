//! The gateway's Prometheus metrics, rendered at `GET /metrics`.
//!
//! A family is registered where it is made, in the order of the exposition: the gateway's own ([`Metrics`]), the
//! harness's under an admission policy ([`crate::harness`]), then the one engine's ([`EngineSeries`]) or the nodes'
//! ([`crate::nodes`]). `metrics.txt` and `metrics-nodes.txt` hold the exposition before any traffic.
//!
//! Every label takes its values from a fixed set or from the configuration (tenants, nodes), so the number of series
//! is bounded. Series whose labels are fixed are made at start: they export zero before traffic, and a request updates
//! them without a lock or a hash. Only the families labeled by tenant are looked up per request.

use std::sync::Arc;
use std::time::Duration;

use flatshare_proto::SloClass;
use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::encoding::text::encode;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::metrics::histogram::Histogram;
use prometheus_client::registry::{Metric, Registry, Unit};

use crate::intake;
use crate::sanitize::sanitized_fields;
use crate::types::{EngineState, ErrorEvent, Outcome, Route, UpstreamError};
use crate::usage::Usage;

/// A label set of fixed values.
pub(crate) type Labels<const N: usize> = [(&'static str, &'static str); N];

/// A series for each class, strictest first, as [`SloClass`] numbers them.
pub(crate) type ByClass<M> = [M; SloClass::ALL.len()];

/// The registry of the gateway's families.
pub(crate) fn registry() -> Registry {
    Registry::with_prefix("flatshare_gateway")
}

/// The OpenMetrics text exposition.
pub(crate) fn render(registry: &Registry) -> String {
    let mut text = String::with_capacity(16 << 10);
    encode(&mut text, registry).expect("writing to a String cannot fail");
    text
}

/// Makes a metric, or a family of them, and registers it as `name`.
pub(crate) fn register<M: Metric + Clone + Default>(r: &mut Registry, name: &str, help: &str) -> M {
    let metric = M::default();
    r.register(name, help, metric.clone());
    metric
}

/// Registers a histogram, or a family of them, as `name` in seconds.
pub(crate) fn register_seconds<M: Metric + Clone>(
    r: &mut Registry,
    name: &str,
    help: &str,
    histogram: M,
) -> M {
    r.register_with_unit(name, help, Unit::Seconds, histogram.clone());
    histogram
}

/// The buckets of a wait, a time to first byte or a duration: from realtime turns to long agent turns.
pub(crate) fn latency() -> Histogram {
    Histogram::new([
        0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
        600.0,
    ])
}

/// The buckets of the gateway's own work, from 50 us. 2 ms, its objective, is a bucket bound.
fn overhead() -> Histogram {
    Histogram::new([
        50e-6, 100e-6, 200e-6, 300e-6, 500e-6, 750e-6, 1e-3, 1.5e-3, 2e-3, 5e-3, 10e-3, 50e-3,
    ])
}

/// The series of a family with one label, by its values.
pub(crate) fn series<M: Clone, const N: usize>(
    family: &Family<Labels<1>, M>,
    label: &'static str,
    values: [&'static str; N],
) -> [M; N] {
    values.map(|value| family.get_or_create_owned(&[(label, value)]))
}

/// The series of a family labeled by class.
pub(crate) fn by_class<M: Clone>(family: &Family<Labels<1>, M>) -> ByClass<M> {
    series(family, "class", SloClass::ALL.map(SloClass::as_str))
}

/// The series of a family labeled by class and another label, by that label's values.
pub(crate) fn by_class_and<M: Clone, const N: usize>(
    family: &Family<Labels<2>, M>,
    label: &'static str,
    values: [&'static str; N],
) -> ByClass<[M; N]> {
    SloClass::ALL.map(|class| {
        values.map(|value| family.get_or_create_owned(&[("class", class.as_str()), (label, value)]))
    })
}

/// Whose request it is, on which route and of which class: empty where the gateway does not know.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub(crate) struct Whose {
    pub tenant: Option<Arc<str>>,
    pub route: &'static str,
    pub class: Option<&'static str>,
}

/// Requests counted by whose they are and one label more.
type Counted<L> = Family<(Whose, L), Counter>;

/// The gateway's own series.
#[derive(Debug)]
pub(crate) struct Metrics {
    requests: Counted<[(&'static str, u16); 1]>,
    outcomes: ByClass<[Counter; Outcome::LABELS.len()]>,
    offered: Family<Whose, Counter>,
    admitted: Counted<Labels<1>>,
    terminal: Counted<Labels<1>>,
    /// By inference route, as [`Route`] numbers them.
    overhead: [Histogram; Route::INFERENCE],
    request_body: [Histogram; Route::INFERENCE],
    first_byte: ByClass<Histogram>,
    duration: ByClass<Histogram>,
    sli_valid: ByClass<Counter>,
    sli_good: ByClass<Counter>,
    streams_active: ByClass<Gauge>,
    pub intake: intake::Gauges,
    sanitized: Family<Labels<1>, Counter>,
    class_clamped: Counter,
    upstream_errors: [Counter; UpstreamError::LABELS.len()],
    error_events: ByClass<[Counter; ErrorEvent::LABELS.len()]>,
    events: Family<Labels<3>, Counter>,
    usage_tokens: ByClass<[Counter; 3]>,
}

impl Metrics {
    /// Registers the gateway's families in `r`, in the order of the exposition.
    pub fn new(r: &mut Registry) -> Self {
        let by_route = |family: Family<Labels<1>, Histogram>| {
            std::array::from_fn(|route| {
                family.get_or_create_owned(&[("route", Route::LABELS[route])])
            })
        };
        let metrics = Self {
            requests: register(
                r,
                "requests",
                "API requests by tenant, route, class and response status (499: the client left before the response)",
            ),
            outcomes: by_class_and(
                &register(
                    r,
                    "request_outcomes",
                    "Inference requests with a class, by class and how they ended: one terminal event a request",
                ),
                "outcome",
                Outcome::LABELS,
            ),
            offered: register(
                r,
                "requests_offered",
                "Inference requests received, by tenant, route and class, counted as their class is known",
            ),
            admitted: register(
                r,
                "requests_admitted",
                "Inference requests sent upstream, past the intake, the admission point and the readiness check, by \
                 tenant, route, class and whether an admission policy decided when (policy) or none did (none)",
            ),
            terminal: register(
                r,
                "requests_terminal",
                "Inference requests ended, by tenant, route, class and outcome: one terminal event a request, offered \
                 minus terminal being those in flight",
            ),
            overhead: by_route(register_seconds(
                r,
                "overhead",
                "Time from the end of a request's body to writing the request to the upstream: parse, sanitize, \
                 resolve, connection checkout",
                Family::new_with_constructor(overhead),
            )),
            request_body: by_route(register_seconds(
                r,
                "request_body",
                "Time from receiving a request's headers to the end of its body: the client's upload, which a \
                 direct call to the engine waits for too",
                Family::new_with_constructor(overhead),
            )),
            first_byte: by_class(&register_seconds(
                r,
                "first_byte",
                "Time from receiving a request to the first response body byte from the upstream",
                Family::new_with_constructor(latency),
            )),
            duration: by_class(&register_seconds(
                r,
                "duration",
                "Time from receiving a request to the end of the upstream response",
                Family::new_with_constructor(latency),
            )),
            sli_valid: by_class(&register(
                r,
                "sli_valid",
                "Inference requests the service level counts, by class: every one that ended, but for the client's \
                 faults and its cancellations before the class's first-content objective passed",
            )),
            sli_good: by_class(&register(
                r,
                "sli_good",
                "Valid inference requests that met their class's objective, by class: a 2xx response relayed to its \
                 end (or cancelled by its client after its first content), its first content within the objective",
            )),
            streams_active: by_class(&register(
                r,
                "streams_active",
                "Responses being relayed from the upstream",
            )),
            intake: intake::Gauges {
                in_flight: by_class(&register(
                    r,
                    "in_flight",
                    "Inference requests past the intake, by class: from their headers to their end, reading their \
                     body, waiting at the admission point or relayed",
                )),
                body_bytes: register(
                    r,
                    "buffered_body_bytes",
                    "Bytes of request bodies the gateway holds, which max_buffered_body_bytes bounds",
                ),
                predecessor_in_flight: register(
                    r,
                    "predecessor_in_flight",
                    "A reload's predecessor's requests in flight, which the gateway counts with its own until the \
                     predecessor exits",
                ),
            },
            sanitized: register(
                r,
                "sanitized",
                "Request headers and body fields removed because clients may not set them",
            ),
            class_clamped: register(
                r,
                "class_clamped",
                "Requests whose class was stricter than their tenant's max_class",
            ),
            upstream_errors: series(
                &register(r, "upstream_errors", "Upstream failures by kind"),
                "kind",
                UpstreamError::LABELS,
            ),
            error_events: by_class_and(
                &register(
                    r,
                    "error_events",
                    "Error events sent on event streams before the gateway aborted them, by type: \
                     upstream_unavailable when the upstream broke the stream off, draining when a draining gateway \
                     cut a background stream, upstream_timeout when a deadline passed while the upstream streamed",
                ),
                "type",
                ErrorEvent::LABELS,
            ),
            events: register(
                r,
                "events",
                "Lifecycle events by type, source and whether they repeated an earlier event",
            ),
            usage_tokens: by_class_and(
                &register(
                    r,
                    "usage_tokens",
                    "Tokens reported in response usage, by class and kind",
                ),
                "kind",
                ["prompt", "completion", "cached"],
            ),
        };
        for field in sanitized_fields() {
            drop(metrics.sanitized.get_or_create(&[("field", field)]));
        }
        metrics
    }

    /// The gateway's series, in no registry.
    #[cfg(test)]
    pub fn unregistered() -> Self {
        Self::new(&mut Registry::default())
    }

    /// An API request was answered with `status`.
    pub fn request(&self, whose: Whose, status: u16) {
        self.requests
            .get_or_create(&(whose, [("status", status)]))
            .inc();
    }

    /// An inference request arrived, counted once its class is known or it ended before that.
    pub fn offered(&self, whose: &Whose) {
        self.offered.get_or_create(whose).inc();
    }

    /// An inference request went upstream; `policy` when an admission policy decided when.
    pub fn admitted(&self, whose: Whose, policy: bool) {
        let admission = if policy { "policy" } else { "none" };
        self.admitted
            .get_or_create(&(whose, [("admission", admission)]))
            .inc();
    }

    /// An inference request ended.
    pub fn terminal(&self, whose: Whose, outcome: Outcome) {
        self.terminal
            .get_or_create(&(whose, [("outcome", outcome.as_str())]))
            .inc();
    }

    /// An inference request with a class ended.
    pub fn outcome(&self, class: SloClass, outcome: Outcome) {
        self.outcomes[class as usize][outcome as usize].inc();
    }

    /// A valid request of `class` for the service level, which met its objective or not.
    pub fn sli(&self, class: SloClass, good: bool) {
        self.sli_valid[class as usize].inc();
        if good {
            self.sli_good[class as usize].inc();
        }
    }

    /// How long the body of a request of `route`, an inference route, took to arrive after its headers.
    pub fn request_body(&self, route: Route, elapsed: Duration) {
        self.request_body[route as usize].observe(elapsed.as_secs_f64());
    }

    /// The overhead histogram of `route`, an inference route, observed when the upstream request is written.
    pub fn overhead(&self, route: Route) -> Histogram {
        self.overhead[route as usize].clone()
    }

    pub fn first_byte(&self, class: SloClass, elapsed: Duration) {
        self.first_byte[class as usize].observe(elapsed.as_secs_f64());
    }

    pub fn duration(&self, class: SloClass, elapsed: Duration) {
        self.duration[class as usize].observe(elapsed.as_secs_f64());
    }

    /// Counts a stream as active until the returned guard drops.
    pub fn stream_started(&self, class: SloClass) -> GaugeGuard {
        GaugeGuard::new(&self.streams_active[class as usize])
    }

    /// A header or a body field was removed: one of [`sanitized_fields`].
    pub fn sanitized(&self, field: &'static str) {
        self.sanitized.get_or_create(&[("field", field)]).inc();
    }

    pub fn class_clamped(&self) {
        self.class_clamped.inc();
    }

    pub fn upstream_error(&self, kind: UpstreamError) {
        self.upstream_errors[kind as usize].inc();
    }

    /// An event stream got an error event before its abort.
    pub fn error_event(&self, class: SloClass, event: ErrorEvent) {
        self.error_events[class as usize][event as usize].inc();
    }

    /// A lifecycle event arrived.
    pub fn event(&self, r#type: &'static str, source: &'static str, duplicate: bool) {
        let duplicate = if duplicate { "true" } else { "false" };
        let labels = [
            ("type", r#type),
            ("source", source),
            ("duplicate", duplicate),
        ];
        self.events.get_or_create(&labels).inc();
    }

    pub fn usage(&self, class: SloClass, usage: &Usage) {
        let [prompt, completion, cached] = &self.usage_tokens[class as usize];
        prompt.inc_by(usage.prompt);
        completion.inc_by(usage.completion);
        cached.inc_by(usage.cached);
    }

    #[cfg(test)]
    pub fn sanitized_count(&self, field: &'static str) -> u64 {
        self.sanitized
            .get(&[("field", field)])
            .map_or(0, |counter| counter.get())
    }
}

/// One engine's series: the gateway's one upstream's, or a node's.
#[derive(Clone, Debug)]
pub(crate) struct EngineSeries {
    /// 1 while the engine is ready.
    pub ready: Gauge,
    /// 1 for its current state.
    pub state: [Gauge; EngineState::LABELS.len()],
    /// Its canaries by result, in the order of [`CANARY_RESULTS`], and the time they took.
    pub canary: [Counter; 2],
    pub canary_seconds: Histogram,
}

pub(crate) const CANARY_RESULTS: [&str; 2] = ["success", "failure"];

impl EngineSeries {
    /// Registers the families of the gateway's one upstream in `r`, after the others.
    pub fn new(r: &mut Registry) -> Self {
        Self {
            ready: register(
                r,
                "node_ready",
                "Whether the engine is ready (1), or a request found it broken and its /health has not answered since \
                 (0), while its requests are answered 503",
            ),
            state: series(
                &register(
                    r,
                    "engine_state",
                    "The engine's state as inference finds it, 1 for the current one: warming until an inference \
                     succeeds, serving, degraded after the canary failed degraded_after times in a row, drained once \
                     the gateway drains",
                ),
                "state",
                EngineState::LABELS,
            ),
            canary: series(
                &register(
                    r,
                    "canary_probes",
                    "Inference canaries by result: a one-token generation the gateway sends when nothing succeeded \
                     within its interval",
                ),
                "result",
                CANARY_RESULTS,
            ),
            canary_seconds: register_seconds(
                r,
                "canary",
                "Time an inference canary took, to its answer's end or its failure",
                latency(),
            ),
        }
    }
}

/// Counts one in a gauge while it lives: an active stream, or a waiting request.
#[derive(Debug)]
pub(crate) struct GaugeGuard(Gauge);

impl GaugeGuard {
    pub fn new(gauge: &Gauge) -> Self {
        gauge.inc();
        Self(gauge.clone())
    }
}

impl Drop for GaugeGuard {
    fn drop(&mut self) {
        self.0.dec();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::assert_checked_in;
    use crate::{harness, nodes};

    /// An exposition with each family's series in the order of their labels, as a family keeps them in a hash map. The
    /// lines of one series, such as a histogram's sum, count and buckets, keep their order.
    fn sorted(exposition: &str) -> String {
        // A sample's labels, without its bucket's `le`.
        let labels = |sample: &&str| {
            let set = sample.split_once('{').map_or("", |(_, rest)| rest);
            let set = set.split_once('}').map_or(set, |(set, _)| set);
            let kept: Vec<&str> = set.split(',').filter(|l| !l.starts_with("le=")).collect();
            kept.join(",")
        };
        let mut lines: Vec<&str> = exposition.lines().collect();
        for family in lines.split_mut(|line| line.starts_with('#')) {
            family.sort_by_cached_key(labels);
        }
        lines.join("\n") + "\n"
    }

    fn assert_current(file: &str, registry: &Registry) {
        let exposition = sorted(&render(registry));
        assert_checked_in(
            file,
            &exposition,
            "FLATSHARE_GATEWAY_WRITE_METRICS",
            "metrics",
        );
    }

    /// `metrics.txt`: a gateway under the lifecycle policy before any traffic, with every family it can export. The
    /// families whose series traffic makes get one each, at zero, so that the file names them and their labels.
    #[test]
    fn the_checked_in_exposition_is_current() {
        let mut registry = registry();
        let metrics = Metrics::new(&mut registry);
        harness::register_every_family(&mut registry);
        EngineSeries::new(&mut registry);
        let agents = Whose {
            tenant: Some("agents".into()),
            route: Route::ChatCompletions.as_str(),
            class: Some("background"),
        };
        let unknown = Whose {
            tenant: None,
            route: Route::Other.as_str(),
            class: None,
        };
        let event = [
            ("type", "turn_started"),
            ("source", "client"),
            ("duplicate", "false"),
        ];
        drop(
            metrics
                .requests
                .get_or_create(&(unknown, [("status", 404)])),
        );
        drop(metrics.events.get_or_create(&event));
        drop(metrics.offered.get_or_create(&agents));
        let admission = [("admission", "policy")];
        drop(metrics.admitted.get_or_create(&(agents.clone(), admission)));
        let outcome = [("outcome", "completed")];
        drop(metrics.terminal.get_or_create(&(agents, outcome)));
        assert_current("metrics.txt", &registry);
    }

    /// `metrics-nodes.txt`: what a gateway with two `[[nodes]]` exports in place of the one engine's families, before
    /// any traffic.
    #[test]
    fn the_checked_in_node_exposition_is_current() {
        let mut registry = registry();
        nodes::metrics::Metrics::new(&mut registry, &["phastform".into(), "gray".into()]);
        assert_current("metrics-nodes.txt", &registry);
    }

    #[test]
    fn an_update_shows_under_its_labels_and_only_there() {
        let mut registry = registry();
        let metrics = Metrics::new(&mut registry);
        metrics.outcome(SloClass::Background, Outcome::Shed);
        let usage = Usage {
            prompt: 3,
            completion: 2,
            cached: 1,
        };
        metrics.usage(SloClass::Realtime, &usage);
        metrics.first_byte(SloClass::Interactive, Duration::from_millis(1));
        metrics.duration(SloClass::Background, Duration::from_millis(1));
        let _active = metrics.stream_started(SloClass::Realtime);
        metrics.overhead(Route::Responses).observe(1e-4);
        metrics.request_body(Route::Completions, Duration::from_micros(10));
        metrics.upstream_error(UpstreamError::Body);
        metrics.error_event(SloClass::Interactive, ErrorEvent::Draining);
        let text = render(&registry);
        let mut changed: Vec<&str> = text
            .lines()
            .filter(|line| !line.starts_with('#') && !line.contains("_bucket{"))
            .filter(|line| !line.contains("_sum{") && !line.ends_with(" 0"))
            .map(|line| line.trim_start_matches("flatshare_gateway_"))
            .collect();
        changed.sort_unstable();
        assert_eq!(
            changed,
            [
                "duration_seconds_count{class=\"background\"} 1",
                "error_events_total{class=\"interactive\",type=\"draining\"} 1",
                "first_byte_seconds_count{class=\"interactive\"} 1",
                "overhead_seconds_count{route=\"/v1/responses\"} 1",
                "request_body_seconds_count{route=\"/v1/completions\"} 1",
                "request_outcomes_total{class=\"background\",outcome=\"shed\"} 1",
                "streams_active{class=\"realtime\"} 1",
                "upstream_errors_total{kind=\"body\"} 1",
                "usage_tokens_total{class=\"realtime\",kind=\"cached\"} 1",
                "usage_tokens_total{class=\"realtime\",kind=\"completion\"} 2",
                "usage_tokens_total{class=\"realtime\",kind=\"prompt\"} 3",
            ]
        );
    }
}
