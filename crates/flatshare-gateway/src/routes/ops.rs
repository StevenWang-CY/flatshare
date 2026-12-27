//! The operator's routes: `GET /metrics`, `GET /metrics/engine` and `GET /ready`.

use std::time::Duration;

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use http::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use http::{StatusCode, Uri};

use super::{may_read_metrics, refuse};
use crate::answer::Answer;
use crate::metrics::render;
use crate::state::{App, Engines};
use crate::types::EngineState;
use crate::upstream::Upstream;

/// `GET /ready` succeeds while the engine's `/health` has answered within this window.
const READY_WINDOW: Duration = Duration::from_secs(1);

/// How long `GET /metrics/engine` waits for the engine's `/metrics`: Prometheus' default scrape timeout.
const ENGINE_METRICS_TIMEOUT: Duration = Duration::from_secs(10);

pub(crate) async fn metrics(State(app): State<App>, headers: HeaderMap) -> Response {
    if let Err(answer) = may_read_metrics(&app, &headers) {
        return refuse(&app, answer);
    }
    let content_type =
        HeaderValue::from_static("application/openmetrics-text; version=1.0.0; charset=utf-8");
    let exposition = render(&app.shared.registry);
    ([(CONTENT_TYPE, content_type)], exposition).into_response()
}

/// `GET /metrics/engine`: the engine's own `/metrics`, under the rule of the gateway's, so that a scraper reaches it
/// without a TCP route to the engine.
pub(crate) async fn engine_metrics(
    State(app): State<App>,
    headers: HeaderMap,
    uri: Uri,
) -> Response {
    let scraped = async {
        may_read_metrics(&app, &headers)?;
        let upstream = scraped_engine(&app, uri.query())?;
        let scraped = upstream.metrics(ENGINE_METRICS_TIMEOUT).await;
        scraped.map_err(|message| {
            Answer::new(StatusCode::BAD_GATEWAY, "upstream_unavailable", message)
        })
    };
    scraped.await.unwrap_or_else(|answer| refuse(&app, answer))
}

/// The one engine, or with `[[nodes]]` the engine of the node that `?node=NAME` names.
fn scraped_engine<'a>(app: &'a App, query: Option<&str>) -> Result<&'a Upstream, Answer> {
    let nodes = match &app.shared.engines {
        Engines::One(engine) => return Ok(&engine.upstream),
        Engines::Nodes(nodes) => nodes,
    };
    let names: Vec<&str> = nodes.list.iter().map(|node| &*node.name).collect();
    let names = names.join(", ");
    let asked = query.and_then(|q| q.split('&').find_map(|pair| pair.strip_prefix("node=")));
    let Some(name) = asked else {
        let message = format!("name a node: /metrics/engine?node=NAME, of {names}");
        return Err(Answer::new(
            StatusCode::BAD_REQUEST,
            "node_required",
            message,
        ));
    };
    let node = nodes.named(name).ok_or_else(|| {
        let message = format!("no node {name:?}: the nodes are {names}");
        Answer::new(StatusCode::NOT_FOUND, "unknown_node", message)
    })?;
    Ok(&node.engine.upstream)
}

/// `GET /ready`: 200 while the engine serves ([`crate::canary`]), its requests go to it, and its `/health` has answered
/// within [`READY_WINDOW`], asking it once more otherwise. With `[[nodes]]`, 200 while an available node takes each
/// role. 503 says what is not ready, and that the gateway drains.
pub(crate) async fn ready(State(app): State<App>) -> Response {
    match readiness(&app).await {
        Ok(()) => (StatusCode::OK, "ready\n").into_response(),
        Err(why) => (StatusCode::SERVICE_UNAVAILABLE, format!("{why}\n")).into_response(),
    }
}

async fn readiness(app: &App) -> Result<(), String> {
    let engine = match &app.shared.engines {
        Engines::One(engine) => engine,
        Engines::Nodes(nodes) => {
            let drained = |state| state == EngineState::Drained;
            if nodes.list.iter().any(|n| drained(n.engine.health.state())) {
                return Err("gateway drained".into());
            }
            return nodes
                .ready()
                .map_err(|role| format!("no healthy node for {role}"));
        }
    };
    let upstream = &engine.upstream;
    let answered = engine.health.state() == EngineState::Serving
        && upstream.ready()
        && upstream.answers(READY_WINDOW).await;
    // Read again: the gateway may have started draining while /health was in flight.
    let state = engine.health.state();
    if state != EngineState::Serving {
        return Err(format!("engine {}", state.as_str()));
    }
    if answered && upstream.ready() {
        Ok(())
    } else {
        Err("upstream not ready".into())
    }
}
