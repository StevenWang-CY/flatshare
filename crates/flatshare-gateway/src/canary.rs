//! The engine's state as inference finds it, which `GET /ready` answers by. An engine's own `/health` says only that
//! its process lives, so one that stalls would look healthy.
//!
//! An engine is `warming` until an inference succeeds, `serving` from then on, and `degraded` once the canary has failed
//! `degraded_after` times in a row with nothing succeeding between. What succeeds is a client's request, or the canary:
//! a one-token completion at the lowest class's priority, outside every bound and count of the gateway. It is sent only
//! while nothing else succeeds, so it adds nothing to an engine that real traffic shows serving: `interval_s` after the
//! last success, and every second while the engine is warming.
//!
//! From the start of the gateway's drain the state shown is `drained`, whatever the engine does. The nodes go on asking
//! whether it serves ([`Health::serves`]), since the calls in flight may still need another node.
//!
//! With `[[nodes]]` a degraded node's engine is asked every second too: it takes no requests, so only its canary can
//! show it serving again. Without a canary an engine is `serving` from the start.

use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use bytes::Bytes;
use flatshare_proto::SloClass;
use http::header::{CONTENT_TYPE, HeaderName, HeaderValue};
use http::uri::PathAndQuery;
use http_body_util::{BodyExt, Limited};
use tokio::sync::Notify;

use crate::config::Canary;
use crate::engine::Engine;
use crate::metrics::EngineSeries;
use crate::sanitize::{REQUEST_ID, request_id, set_priority};
use crate::types::EngineState;
use crate::upstream::{UpstreamBody, causes};

/// How often the canary asks an engine that no request can show serving.
const WARMING_PROBE: Duration = Duration::from_secs(1);

/// The header that names the canary's requests to the engine's logs.
static CANARY_HEADER: HeaderName = HeaderName::from_static("x-flatshare-canary");

/// The canary's request body, its priority aside.
const PROBE: &str = r#""prompt":"ping","max_tokens":1,"temperature":0"#;

/// The engine's state, with the series that export it.
#[derive(Debug)]
pub(crate) struct Health {
    state: Mutex<State>,
    series: EngineSeries,
    /// Woken at each change of state.
    changed: Arc<Notify>,
    /// The engine's node; `None` for a gateway's one upstream, which goes on taking requests while degraded.
    node: Option<Arc<str>>,
}

#[derive(Debug)]
struct State {
    /// What inference says of the engine: never `Drained`.
    engine: EngineState,
    /// Whether the gateway drains.
    drains: bool,
    /// The canaries that failed since the last success.
    failures: u32,
    last_success: Option<Instant>,
    last_probe: Option<Instant>,
}

impl Health {
    /// The state of an engine that starts as `engine`: warming with a canary, serving without one.
    pub fn new(
        engine: EngineState,
        series: EngineSeries,
        changed: Arc<Notify>,
        node: Option<Arc<str>>,
    ) -> Self {
        let health = Self {
            state: Mutex::new(State {
                engine,
                drains: false,
                failures: 0,
                last_success: None,
                last_probe: None,
            }),
            series,
            changed,
            node,
        };
        health.show(&health.lock());
        health
    }

    pub fn state(&self) -> EngineState {
        self.lock().shown()
    }

    /// Whether the engine serves, also while the gateway drains.
    pub fn serves(&self) -> bool {
        self.lock().engine == EngineState::Serving
    }

    /// An inference succeeded: a client's request or the canary.
    pub fn succeeded(&self) {
        let mut state = self.lock();
        state.last_success = Some(Instant::now());
        state.failures = 0;
        if state.engine == EngineState::Serving {
            return;
        }
        if state.engine == EngineState::Degraded {
            let node = self.node.as_deref();
            tracing::info!(node, "the engine serves again: an inference succeeded");
        }
        state.engine = EngineState::Serving;
        self.show(&state);
    }

    /// The canary failed.
    fn failed(&self, degraded_after: u32, cause: &str) {
        let mut state = self.lock();
        // A canary can time out behind requests that succeeded after it was sent: the newer evidence holds.
        if let (Some(start), Some(success)) = (state.last_probe, state.last_success)
            && success >= start
        {
            return;
        }
        state.failures = state.failures.saturating_add(1);
        if state.engine == EngineState::Serving && state.failures >= degraded_after {
            state.engine = EngineState::Degraded;
            self.show(&state);
            let failures = state.failures;
            drop(state);
            tracing::warn!(
                node = self.node.as_deref(),
                failures,
                cause,
                "the engine is degraded: the inference canary failed degraded_after times in a row with nothing \
                 succeeding"
            );
        } else {
            let node = self.node.as_deref();
            tracing::debug!(node, cause, "the inference canary failed");
        }
    }

    /// The gateway drains.
    pub fn drain(&self) {
        let mut state = self.lock();
        state.drains = true;
        self.show(&state);
    }

    /// How long until the canary is next to ask, from `now`; `None` once the gateway drains.
    fn next_probe(&self, canary: &Canary, now: Instant) -> Option<Duration> {
        let state = self.lock();
        let without_requests = match state.shown() {
            EngineState::Drained => return None,
            EngineState::Warming => true,
            EngineState::Degraded => self.node.is_some(),
            EngineState::Serving => false,
        };
        let due = if without_requests {
            let soon = WARMING_PROBE.min(canary.interval);
            state.last_probe.map(|at| at + soon)
        } else {
            let last = state.last_success.max(state.last_probe);
            last.map(|at| at + canary.interval)
        };
        Some(due.map_or(Duration::ZERO, |due| due.saturating_duration_since(now)))
    }

    fn probed(&self, now: Instant) {
        self.lock().last_probe = Some(now);
    }

    /// Exports the state and tells of its change, under the state's lock.
    fn show(&self, state: &State) {
        for (label, gauge) in self.series.state.iter().enumerate() {
            gauge.set(i64::from(label == state.shown() as usize));
        }
        self.changed.notify_waiters();
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl State {
    /// The state as `GET /ready`, the metrics and `GET /nodes` give it.
    fn shown(&self) -> EngineState {
        if self.drains {
            EngineState::Drained
        } else {
            self.engine
        }
    }
}

/// Asks the engine for a token whenever nothing succeeded within the canary's interval, until the gateway drains or
/// is gone.
pub(crate) async fn run(engine: Weak<Engine>, canary: Canary) {
    loop {
        let Some(engine) = engine.upgrade() else {
            return;
        };
        let health = &engine.health;
        let Some(wait) = health.next_probe(&canary, Instant::now()) else {
            return;
        };
        if !wait.is_zero() {
            drop(engine);
            tokio::time::sleep(wait).await;
            // A success meanwhile moves the next canary on.
            continue;
        }
        let started = Instant::now();
        health.probed(started);
        let result = probe(&engine, canary.timeout).await;
        let [succeeded, failed] = &health.series.canary;
        if result.is_ok() { succeeded } else { failed }.inc();
        let elapsed = started.elapsed().as_secs_f64();
        health.series.canary_seconds.observe(elapsed);
        match result {
            Ok(()) => health.succeeded(),
            Err(cause) => health.failed(canary.degraded_after, &cause),
        }
    }
}

/// One canary: a one-token completion, read to its end within `timeout`.
async fn probe(engine: &Engine, timeout: Duration) -> Result<(), String> {
    let class = SloClass::Background;
    let signals = engine.priority;
    let body = match signals.body {
        true => format!("{{{PROBE},\"priority\":{}}}", class.engine_priority()),
        false => format!("{{{PROBE}}}"),
    };
    let uri = engine
        .upstream
        .uri(PathAndQuery::from_static("/v1/completions"));
    let mut request = http::Request::post(uri)
        .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
        .header(CANARY_HEADER.clone(), HeaderValue::from_static("1"))
        .header(REQUEST_ID.clone(), request_id())
        .body(UpstreamBody::plain(Bytes::from(body)))
        .expect("a POST with a valid URI is a valid request");
    set_priority(request.headers_mut(), class, signals);
    let attempt = async {
        let response = engine
            .upstream
            .request(request)
            .await
            .map_err(|err| format!("the canary failed: {}", causes(&err)))?;
        let status = response.status();
        // A completion of one token is a few hundred bytes.
        let body = Limited::new(response.into_body(), 64 << 10)
            .collect()
            .await
            .map_err(|err| format!("the canary's answer broke off: {err}"))?;
        if !status.is_success() {
            return Err(format!("the canary got {status}"));
        }
        check_completion(&body.to_bytes())
    };
    tokio::time::timeout(timeout, attempt)
        .await
        .map_err(|_| format!("the canary got no answer within {timeout:?}"))?
}

/// Whether the answer is a finished completion of one token, by the engine's count: a stop token can decode to nothing.
fn check_completion(body: &[u8]) -> Result<(), String> {
    let reply: serde_json::Value =
        serde_json::from_slice(body).map_err(|_| "the canary received invalid JSON")?;
    if reply["error"].is_null()
        && reply["usage"]["completion_tokens"].as_u64() == Some(1)
        && matches!(
            reply["choices"][0]["finish_reason"].as_str(),
            Some("length" | "stop")
        )
    {
        Ok(())
    } else {
        Err("the canary received no finished one-token completion".into())
    }
}

#[cfg(test)]
mod tests {
    use EngineState::*;
    use prometheus_client::metrics::gauge::Gauge;
    use prometheus_client::registry::Registry;

    use super::*;

    const CANARY: Canary = Canary {
        interval: Duration::from_secs(30),
        timeout: Duration::from_secs(60),
        degraded_after: 2,
    };

    /// The state of a warming engine, of the node `node` if it is one's.
    fn health(node: Option<&str>) -> Health {
        let series = EngineSeries::new(&mut Registry::default());
        Health::new(Warming, series, Arc::default(), node.map(Arc::from))
    }

    #[test]
    fn a_canary_requires_one_finished_token_even_when_it_decodes_to_no_text() {
        let stop =
            r#"{"choices":[{"finish_reason":"stop","text":""}],"usage":{"completion_tokens":1}}"#;
        assert!(check_completion(stop.as_bytes()).is_ok());
        for invalid in [
            String::new(),
            "{}".to_owned(),
            stop.replace(":1", ":0"),
            stop.replace("stop", "error"),
            stop.replace("{\"choices", "{\"error\":{},\"choices"),
        ] {
            assert!(check_completion(invalid.as_bytes()).is_err(), "{invalid}");
        }
    }

    #[test]
    fn the_states_follow_successes_failures_and_the_drain() {
        let health = health(None);
        let succeed = || health.succeeded();
        let fail = || {
            health.probed(Instant::now());
            health.failed(2, "slow");
        };
        let drain = || health.drain();
        for (step, (change, state, serves)) in [
            // Failing while warming keeps it warming: it never served.
            (&fail as &dyn Fn(), Warming, false),
            (&fail, Warming, false),
            (&succeed, Serving, true),
            // Two failures in a row with nothing succeeding between degrade it; one success serves again.
            (&fail, Serving, true),
            (&succeed, Serving, true),
            (&fail, Serving, true),
            (&fail, Degraded, false),
            // The drain hides what the engine does and changes nothing of it.
            (&drain, Drained, false),
            (&succeed, Drained, true),
        ]
        .into_iter()
        .enumerate()
        {
            change();
            assert_eq!(health.state(), state, "step {step}");
            assert_eq!(health.serves(), serves, "step {step}");
            let shown = health.series.state.each_ref().map(Gauge::get);
            assert_eq!(shown.iter().sum::<i64>(), 1);
            assert_eq!(shown[state as usize], 1);
        }
    }

    #[test]
    fn a_slow_canary_does_not_degrade_an_engine_that_served_after_it_was_sent() {
        let health = health(None);
        health.probed(Instant::now());
        health.succeeded();
        health.failed(1, "timeout");
        assert_eq!(health.state(), Serving);
        health.probed(Instant::now() + Duration::from_secs(30));
        health.failed(1, "timeout");
        assert_eq!(health.state(), Degraded);
    }

    #[test]
    fn the_canary_asks_only_when_nothing_succeeded_within_its_interval() {
        // A degraded engine that goes on taking requests is asked every interval, and a node's every second.
        for (node, degraded) in [(None, CANARY.interval), (Some("a"), WARMING_PROBE)] {
            let health = health(node);
            let next = |now| health.next_probe(&CANARY, now);
            let start = Instant::now();
            assert_eq!(next(start), Some(Duration::ZERO));
            health.probed(start);
            assert_eq!(next(start), Some(WARMING_PROBE));
            // Serving: an interval after the last success or canary, whichever is later.
            health.succeeded();
            let wait = next(Instant::now()).unwrap();
            assert!(wait > Duration::from_secs(29) && wait <= CANARY.interval);
            let later = Instant::now() + CANARY.interval;
            assert_eq!(next(later), Some(Duration::ZERO));
            health.probed(later);
            assert_eq!(next(later), Some(CANARY.interval));
            health.failed(1, "slow");
            assert_eq!((health.state(), next(later)), (Degraded, Some(degraded)));
            health.drain();
            assert_eq!(next(later), None);
        }
    }
}
