//! The operator's routes: `GET /metrics`, `GET /metrics/engine` and `GET /ready`.

use std::time::Duration;

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use flatshare_proto::SloClass;
use http::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use http::{StatusCode, Uri};

use super::{may_read_metrics, refuse};
use crate::answer::Answer;
use crate::config::{ListenAddr, UpstreamAddr, Upstreams};
use crate::metrics::render;
use crate::state::{App, Engines};
use crate::types::EngineState;
use crate::upstream::{LocalEngine, Peer, Upstream};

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
pub(crate) async fn ready(State(app): State<App>, request: axum::extract::Request) -> Response {
    if let Err(why) = readiness(&app).await {
        return (StatusCode::SERVICE_UNAVAILABLE, format!("{why}\n")).into_response();
    }
    if app.private && request.uri().query() == Some("local") {
        return match local(&app, request.headers()).await {
            Some(details) => {
                ([(CONTENT_TYPE, "application/json")], format!("{details}\n")).into_response()
            }
            None => (
                StatusCode::CONFLICT,
                "no local voice and interactive pair\n",
            )
                .into_response(),
        };
    }
    (StatusCode::OK, "ready\n").into_response()
}

/// On the voice socket only, tell a local interactive client which listener reaches this same
/// engine. The configuration on disk may already describe a different gateway.
async fn local(app: &App, headers: &HeaderMap) -> Option<serde_json::Value> {
    let config = &app.shared.config;
    let Upstreams::One(UpstreamAddr::Unix(path)) = &config.upstreams else {
        return None;
    };
    let voice = &config.tenants[app.listener_tenant?];
    let agent = app.shared.tenants.authenticate(headers, None)?;
    let interactive = if agent.trusted || agent.allow_class_header {
        agent.max_class <= SloClass::Interactive
    } else {
        agent.default_class == SloClass::Interactive
    };
    if !interactive
        || voice.default_class != SloClass::Realtime
        || !config.engine.priority.vllm_header
    {
        return None;
    }
    let tcp = config
        .listeners
        .iter()
        .find_map(|listen| match listen.addr {
            ListenAddr::Tcp(addr) if addr.is_ipv4() => Some(addr),
            _ => None,
        })?;
    let peer = tokio::time::timeout(READY_WINDOW, Peer::at(path))
        .await
        .ok()?
        .ok()?;
    let local = app
        .shared
        .local
        .get_or_init(|| LocalEngine::new(path, peer, config.engine.idle_timeout));
    if local.peer != peer {
        return None;
    }
    Some(serde_json::json!({
        "pid": std::process::id(),
        "engine_pid": peer.pid,
        "socket_id": peer.socket,
        "instance": app.shared.instance,
        "tcp": tcp,
        "engine": path,
        "max_reply_tokens": config.class(SloClass::Interactive).max_reply_tokens,
    }))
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
