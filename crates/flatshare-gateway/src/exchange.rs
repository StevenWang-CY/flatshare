//! One record per request, from its receipt to its end: what the gateway resolved, where the request went and how it
//! ended. Dropping the record writes the request's metrics and its log line, so every exit path is recorded exactly
//! once, including a client that leaves while its handler waits, when hyper drops the handler's future.
//!
//! An inference request is offered once, as its class is known or at its end, admitted once if it went upstream, and
//! ended once, with one [`Outcome`]. The service level counts it unless its client is at fault or left before the
//! class's first-content objective had passed ([`Exchange::judged`]).

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::response::{IntoResponse, Response};
use flatshare_core::admission::Deferral;
use flatshare_proto::{SessionId, SloClass};
use http::StatusCode;
use http::header::{CONTENT_TYPE, HeaderMap, HeaderValue, RETRY_AFTER};
use serde_json::Value;
use tracing::Level;

use crate::answer::Answer;
use crate::auth::Tenant;
use crate::config::ClassConfig;
use crate::engine::Engine;
use crate::intake::Permit;
use crate::metrics::{Metrics, Whose};
use crate::nodes::Placed;
use crate::sanitize::{REQUEST_ID, RESOLVED_SESSION_ID, request_id, session_header};
use crate::types::{Outcome, Route};
use crate::usage::Summary;

/// The status recorded for a request whose client left before any response: nginx's "client closed request".
const CLIENT_CLOSED: u16 = 499;

#[derive(Debug)]
pub(crate) struct Exchange {
    pub metrics: Arc<Metrics>,
    /// Sent upstream as `X-Request-Id` and returned to the client.
    pub id: HeaderValue,
    route: Route,
    pub received: Instant,
    pub tenant: Option<Arc<str>>,
    pub class: Option<SloClass>,
    /// The class's first-content objective.
    objective: Option<Duration>,
    pub session: Option<SessionId>,
    /// The request's place in the intake and its body's bytes, given back when the record ends.
    pub permit: Option<Permit>,
    /// The engine of an inference request, whose success shows that it generates.
    pub engine: Option<Arc<Engine>>,
    /// With `[[nodes]]`, its node, and its place there, given back when the record ends.
    pub node: Option<Arc<str>>,
    pub placed: Option<Placed>,
    /// How many times it was sent again on another node after its node failed before its first content.
    pub retries: u32,
    pub harness: Harness,
    /// How long it waited before it went upstream: at the admission point, or held back by a node that covers.
    pub admission_wait: Option<Duration>,
    /// Whether it went upstream.
    forwarded: bool,
    /// The status sent to the client; `None` until a response exists.
    pub status: Option<StatusCode>,
    pub first_byte: Option<Duration>,
    pub summary: Summary,
    /// How it ended, once a step knows, and why.
    outcome: Option<Outcome>,
    pub error: Option<String>,
}

/// What the evaluation's harness did with a request.
#[derive(Debug, Default)]
pub(crate) struct Harness {
    /// Why the lifecycle policy deferred it, and whether it admitted it regardless, after `max_defer_s`.
    pub deferred: Option<Deferral>,
    pub aged: bool,
    /// Whether the lifecycle policy capped its reply.
    pub degraded: bool,
    /// How many times preempt-resubmit sent it again.
    pub resubmits: u32,
}

impl Exchange {
    pub fn new(metrics: &Arc<Metrics>, route: Route) -> Self {
        Self {
            metrics: Arc::clone(metrics),
            id: request_id(),
            route,
            received: Instant::now(),
            tenant: None,
            class: None,
            objective: None,
            session: None,
            permit: None,
            engine: None,
            node: None,
            placed: None,
            retries: 0,
            harness: Harness::default(),
            admission_wait: None,
            forwarded: false,
            status: None,
            first_byte: None,
            summary: Summary::default(),
            outcome: None,
            error: None,
        }
    }

    pub fn belongs_to(&mut self, tenant: &Tenant) {
        self.tenant = Some(Arc::clone(&tenant.name));
    }

    /// The class of an inference request is known, which offers it.
    pub fn classify(&mut self, class: SloClass, config: &ClassConfig) {
        self.class = Some(class);
        self.objective = config.first_content_objective;
        self.metrics.offered(&self.whose());
    }

    /// The request goes to a node: its place on another node goes.
    pub fn place_on(&mut self, placed: Placed) {
        self.node = Some(Arc::clone(&placed.node.name));
        self.engine = Some(Arc::clone(&placed.node.engine));
        self.placed = Some(placed);
    }

    /// The request goes upstream; `policy` when an admission policy decided when.
    pub fn admit(&mut self, policy: bool) {
        self.forwarded = true;
        if self.route.is_inference() {
            self.metrics.admitted(self.whose(), policy);
        }
    }

    /// The first byte of the response arrived. In a 2xx response it shows that the engine generates.
    pub fn began(&mut self) {
        self.first_byte = Some(self.received.elapsed());
        if self.status.is_some_and(|status| status.is_success()) {
            self.succeeded();
        }
    }

    fn succeeded(&self) {
        if let Some(engine) = &self.engine {
            engine.health.succeeded();
        }
    }

    /// Adds the request id and, once resolved, the session id to response headers.
    pub fn decorate(&self, headers: &mut HeaderMap) {
        headers.insert(REQUEST_ID.clone(), self.id.clone());
        if let Some(session) = &self.session {
            headers.insert(RESOLVED_SESSION_ID.clone(), session_header(session));
        }
    }

    /// Answers a control route's request.
    pub fn respond(self, answer: Result<(StatusCode, Value), Answer>) -> Response {
        match answer {
            Ok((status, body)) => self.send(status, &body),
            Err(answer) => self.answer(answer),
        }
    }

    /// Answers with an error, which is how the request ended.
    pub fn answer(mut self, answer: Answer) -> Response {
        let mut error = serde_json::json!({
            "message": answer.message, "type": answer.kind(), "code": answer.code,
        });
        if let Some(param) = answer.param {
            error["param"] = param.into();
        }
        self.outcome = Some(answer.outcome);
        self.error = Some(answer.message);
        let mut response = self.send(answer.status, &serde_json::json!({"error": error}));
        if answer.retry {
            let headers = response.headers_mut();
            headers.insert(RETRY_AFTER, HeaderValue::from_static("1"));
        }
        response
    }

    fn send(mut self, status: StatusCode, body: &Value) -> Response {
        let content_type = [(CONTENT_TYPE, HeaderValue::from_static("application/json"))];
        let mut response = (status, content_type, body.to_string()).into_response();
        self.decorate(response.headers_mut());
        self.status = Some(status);
        response
    }

    /// Records how a request with a response ended.
    pub fn finish(mut self, outcome: Outcome) {
        self.outcome = Some(outcome);
    }

    fn whose(&self) -> Whose {
        Whose {
            tenant: self.tenant.clone(),
            route: self.route.as_str(),
            class: self.class.map(SloClass::as_str),
        }
    }

    /// How the request ended. A response relayed to its end is `completed` only with a 2xx status. Without an outcome,
    /// the client left before a response, or the process exited at the drain's timeout and dropped the relay that would
    /// have said how the response ended.
    fn terminal(&self) -> Outcome {
        match (self.outcome, self.status) {
            (Some(Outcome::Completed), Some(status)) if status.is_client_error() => {
                Outcome::UpstreamClientError
            }
            (Some(Outcome::Completed), Some(status)) if !status.is_success() => {
                Outcome::UpstreamServerError
            }
            (Some(outcome), _) => outcome,
            (None, Some(_)) => Outcome::Drained,
            (None, None) => Outcome::Cancelled,
        }
    }

    /// Whether the service level counts a request of a class that ended with `outcome` after `total` as good; `None`
    /// when it does not count it. A completed request is good if its first content came within the class's objective.
    /// So is one whose client left after that; one whose client left once the objective had passed without it is not.
    fn judged(&self, outcome: Outcome, total: Duration) -> Option<bool> {
        let within = |first: Duration| self.objective.is_none_or(|objective| first <= objective);
        match outcome {
            outcome if outcome.clients_fault() => None,
            Outcome::Completed => Some(self.first_byte.is_some_and(within)),
            Outcome::Cancelled => match (self.objective, self.first_byte) {
                (Some(_), Some(first)) => Some(within(first)),
                (Some(objective), None) if total > objective => Some(false),
                _ => None,
            },
            _ => Some(false),
        }
    }

    fn count(&self, status: u16, outcome: Option<Outcome>, total: Duration) {
        let metrics = &self.metrics;
        metrics.request(self.whose(), status);
        if let (true, Some(outcome)) = (self.route.is_inference(), outcome) {
            // A request that ended before its class was known is offered as it ends.
            if self.class.is_none() {
                metrics.offered(&self.whose());
            }
            metrics.terminal(self.whose(), outcome);
            if let Some(class) = self.class {
                metrics.outcome(class, outcome);
                if let Some(good) = self.judged(outcome, total) {
                    metrics.sli(class, good);
                }
            }
            if outcome == Outcome::Completed {
                self.succeeded();
            }
        }
        if let (Some(class), true) = (self.class, self.forwarded) {
            metrics.duration(class, total);
            if let Some(first_byte) = self.first_byte {
                metrics.first_byte(class, first_byte);
            }
            if let Some(usage) = &self.summary.usage {
                metrics.usage(class, usage);
            }
        }
    }
}

impl Drop for Exchange {
    fn drop(&mut self) {
        let status = self.status.map_or(CLIENT_CLOSED, |s| s.as_u16());
        let total = self.received.elapsed();
        // Every inference request has an outcome, and a proxied model list one if it went upstream.
        let outcome = (self.route.is_inference() || self.forwarded).then(|| self.terminal());
        self.count(status, outcome, total);

        let usage = self.summary.usage;
        let harness = &self.harness;
        let ms = |d: Duration| d.as_micros() as f64 / 1e3;
        // An event's level is a constant of its call site.
        macro_rules! request_line {
            ($level:expr) => {
                tracing::event!(
                    target: "flatshare_gateway::request",
                    $level,
                    request_id = self.id.to_str().unwrap_or_default(),
                    tenant = self.tenant.as_deref(),
                    session = self.session.as_ref().map(SessionId::as_str),
                    node = self.node.as_deref(),
                    class = self.class.map(SloClass::as_str),
                    route = self.route.as_str(),
                    status,
                    outcome = outcome.map(Outcome::as_str),
                    admission_wait_ms = self.admission_wait.map(ms),
                    deferred = harness.deferred.map(Deferral::as_str),
                    aged = harness.aged.then_some(true),
                    degraded = harness.degraded.then_some(true),
                    resubmits = (harness.resubmits > 0).then_some(harness.resubmits),
                    retries = (self.retries > 0).then_some(self.retries),
                    first_byte_ms = self.first_byte.map(ms),
                    total_ms = ms(total),
                    prompt_tokens = usage.map(|u| u.prompt),
                    completion_tokens = usage.map(|u| u.completion),
                    cached_tokens = usage.map(|u| u.cached),
                    finish_reason = self.summary.finish_reason.as_deref(),
                    error = self.error.as_deref(),
                    "request"
                )
            };
        }
        if status >= 500 || outcome.is_some_and(Outcome::failed) {
            request_line!(Level::WARN);
        } else {
            request_line!(Level::INFO);
        }
    }
}

#[cfg(test)]
mod tests {
    use flatshare_proto::SloClass::Realtime;
    use http_body_util::BodyExt;

    use super::*;
    use crate::deadline::{Deadlines, Phase, Timeout};
    use crate::nodes::Unplaced;
    use crate::relay::error_event;
    use crate::types::ErrorEvent;
    use crate::util::assert_checked_in;

    /// The errors the voice worker reads, as the gateway sends them, which `python/flatshare_voice`'s tests send from
    /// their fake gateways. An answer's `code` says what failed, and an event's `type` does.
    #[tokio::test]
    async fn the_errors_fixture_is_current() {
        let metrics = Arc::new(Metrics::unregistered());
        let late = Deadlines::new(Realtime, &ClassConfig::defaults(Realtime), Instant::now());
        let mut answers = Vec::new();
        for (route, answer) in [
            // A gateway without [[nodes]]: the fallback's answer to POST /v1/sessions.
            (
                Route::Other,
                Answer::new(
                    StatusCode::NOT_FOUND,
                    "not_found",
                    "no such route: POST /v1/sessions",
                ),
            ),
            (Route::Sessions, Unplaced::NoCallSlot.answer(Realtime)),
            (Route::Sessions, Unplaced::NoNode.answer(Realtime)),
            (Route::Sessions, Unplaced::Full.answer(Realtime)),
            (
                Route::ChatCompletions,
                Answer::new(
                    StatusCode::BAD_GATEWAY,
                    "upstream_unavailable",
                    "the upstream response broke off before its first byte",
                ),
            ),
            (
                Route::ChatCompletions,
                Answer {
                    message: "the request passed its first_content_timeout_s".into(),
                    ..late.answer(Phase::Upstream, Timeout::FirstContent)
                },
            ),
            (Route::ChatCompletions, Unplaced::NoNode.answer(Realtime)),
            (
                Route::ChatCompletions,
                Answer::unavailable(
                    "in_flight_limit",
                    Outcome::RefusedInFlight,
                    "the gateway has max_in_flight requests in flight",
                ),
            ),
            (
                Route::ChatCompletions,
                Answer::new(
                    StatusCode::BAD_REQUEST,
                    "invalid_json",
                    "the request body is not valid JSON",
                ),
            ),
        ] {
            let response = Exchange::new(&metrics, route).answer(answer);
            let status = response.status().as_u16();
            let body = response.into_body().collect().await.unwrap().to_bytes();
            let body: Value = serde_json::from_slice(&body).unwrap();
            let entry =
                serde_json::json!({"status": status, "code": body["error"]["code"], "body": body});
            answers.push(entry.to_string());
        }
        let events = [
            ErrorEvent::Upstream,
            ErrorEvent::Timeout,
            ErrorEvent::Draining,
        ]
        .map(|kind| {
            let data = error_event(kind, "the upstream stream broke off", true);
            let data = String::from_utf8(data.to_vec()).unwrap();
            serde_json::json!({"type": kind.as_str(), "data": data}).to_string()
        });
        let about = "The gateway's errors that the voice worker reads (src/exchange.rs, src/relay.rs). Each answer has \
                     its status and its body: the error's code says what failed, and its type is the OpenAI class \
                     of its status. Each event is the line a stream ends with, whose type says what failed and whose \
                     code is the status. Written by `make gateway-fixtures`, checked by the gateway's tests, and sent \
                     by the fake gateways of python/flatshare_voice's tests. The messages are examples.";
        let fixture = format!(
            "{{\n  \"about\": {},\n  \"answers\": [\n    {}\n  ],\n  \"events\": [\n    {}\n  ]\n}}\n",
            serde_json::to_string(about).unwrap(),
            answers.join(",\n    "),
            events.join(",\n    ")
        );
        assert_checked_in(
            "tests/fixtures/errors.json",
            &fixture,
            "FLATSHARE_GATEWAY_WRITE_FIXTURES",
            "gateway-fixtures",
        );
    }
}
