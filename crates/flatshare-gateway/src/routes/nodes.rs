//! The routes a gateway with `[[nodes]]` adds: `POST /v1/sessions`, with which the voice worker places a call and
//! learns which node's speech servers to use, `DELETE /v1/sessions/{id}`, which ends a placement, and `GET /nodes`.

use std::sync::Arc;

use axum::extract::rejection::PathRejection;
use axum::extract::{Path, Request, State};
use axum::response::{IntoResponse, Response};
use flatshare_proto::{SessionId, SloClass};
use http::StatusCode;
use http::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::Deserialize;
use serde_json::Value;

use super::{may_read_metrics, read_control_body, refuse, trusted_tenant};
use crate::answer::Answer;
use crate::exchange::Exchange;
use crate::nodes::{Asked, Nodes};
use crate::sessions::Key;
use crate::state::App;
use crate::types::Route;
use crate::upstream::Upstream;

type NodesApp = State<(App, Arc<Nodes>)>;

/// The body of `POST /v1/sessions`; unknown fields are ignored.
#[derive(Deserialize)]
struct Session {
    session_id: SessionId,
    /// The tenant's `default_class` when absent.
    class: Option<SloClass>,
}

/// `POST /v1/sessions`: 200 `{"session_id", "class", "node", "stt", "tts"}`, the node the session is placed on, placed
/// now if it has none or its node does not keep it, and that node's speech servers, `null` for one it has not. Asking
/// again answers the same node while the placement holds.
pub(crate) async fn place(State((app, nodes)): NodesApp, request: Request) -> Response {
    let mut ex = Exchange::new(&app.shared.metrics, Route::Sessions);
    let answer = placed(&app, &nodes, &mut ex, request).await;
    ex.respond(answer)
}

async fn placed(
    app: &App,
    nodes: &Nodes,
    ex: &mut Exchange,
    request: Request,
) -> Result<(StatusCode, Value), Answer> {
    let tenant = trusted_tenant(app, ex, request.headers(), "place sessions")?;
    let body = request.into_body();
    let (body, _held) = read_control_body(app, ex, body, "session", "ask again").await?;
    let session: Session = serde_json::from_slice(&body).map_err(|err| {
        let message = format!("expected {{\"session_id\": ..., \"class\": ...}}: {err}");
        Answer::new(StatusCode::BAD_REQUEST, "invalid_session", message)
    })?;
    // As for a request, a class stricter than the tenant's max_class is clamped to it.
    let wanted = session.class.unwrap_or(tenant.default_class);
    let class = wanted.max(tenant.max_class);
    if class != wanted {
        app.shared.metrics.class_clamped();
    }
    ex.class = Some(class);
    ex.session = Some(session.session_id.clone());
    let asked = Asked {
        session: Some(Key::new(tenant, &session.session_id)),
        class,
        trusted: tenant.trusted,
    };
    let node = nodes
        .session(&asked)
        .map_err(|unplaced| unplaced.answer(class))?;
    ex.node = Some(Arc::clone(&node.name));
    let address = |speech: &Option<Upstream>| speech.as_ref().map(|s| s.addr().to_string());
    let body = serde_json::json!({
        "session_id": session.session_id.as_str(),
        "class": class,
        "node": &*node.name,
        "stt": address(&node.stt),
        "tts": address(&node.tts),
    });
    Ok((StatusCode::OK, body))
}

/// `DELETE /v1/sessions/{id}`: ends the placement of the session, which frees its call or agent slot at once, and
/// answers 200 `{"session_id", "ended"}`, `ended` false for a session that had none, so that ending one twice succeeds.
pub(crate) async fn end(
    State((app, nodes)): NodesApp,
    id: Result<Path<String>, PathRejection>,
    headers: HeaderMap,
) -> Response {
    let mut ex = Exchange::new(&app.shared.metrics, Route::Session);
    let answer = ended(&app, &nodes, &mut ex, id, &headers);
    ex.respond(answer)
}

fn ended(
    app: &App,
    nodes: &Nodes,
    ex: &mut Exchange,
    id: Result<Path<String>, PathRejection>,
    headers: &HeaderMap,
) -> Result<(StatusCode, Value), Answer> {
    let tenant = trusted_tenant(app, ex, headers, "end sessions")?;
    let session = id
        .map_err(|rejection| rejection.body_text())
        .and_then(|Path(id)| SessionId::new(id).map_err(|err| err.to_string()))
        .map_err(|err| {
            let message = format!("expected a session id in the path: {err}");
            Answer::new(StatusCode::BAD_REQUEST, "invalid_session", message)
        })?;
    let node = nodes.end(&Key::new(tenant, &session));
    ex.node = node.map(|node| Arc::clone(&node.name));
    let body = serde_json::json!({"session_id": session.as_str(), "ended": node.is_some()});
    ex.session = Some(session);
    Ok((StatusCode::OK, body))
}

/// `GET /nodes`: the nodes as the gateway judges them, read under the metrics' rule.
pub(crate) async fn list(State((app, nodes)): NodesApp, headers: HeaderMap) -> Response {
    if let Err(answer) = may_read_metrics(&app, &headers) {
        return refuse(&app, answer);
    }
    let content_type = HeaderValue::from_static("application/json");
    let body = format!("{}\n", nodes.describe());
    ([(CONTENT_TYPE, content_type)], body).into_response()
}
