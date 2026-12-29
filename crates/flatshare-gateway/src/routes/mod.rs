//! The gateway's HTTP routes, and what the control routes share: the lifecycle events' ([`events`]), the nodes'
//! ([`nodes`]) and the operator's ([`ops`]). The inference routes' handlers are in [`crate::proxy`].

mod events;
mod nodes;
mod ops;

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::{MethodRouter, delete, get, post};
use bytes::Bytes;
use flatshare_proto::SloClass;
use http::header::HeaderMap;
use http::{Method, StatusCode, Uri};

use crate::answer::Answer;
use crate::auth::{self, Tenant};
use crate::body::{self, Unread};
use crate::deadline::Deadlines;
use crate::exchange::Exchange;
use crate::intake::BodyBytes;
use crate::proxy::{self, authenticate};
use crate::state::App;
use crate::types::Route;

/// The routes of one listener's requests.
pub(crate) fn router(app: App) -> Router {
    // Without [[nodes]] none of these exists: their paths are 404.
    let router = match app.shared.nodes() {
        Some(nodes) => Router::new()
            .route("/v1/sessions", post(nodes::place))
            .route("/v1/sessions/{id}", delete(nodes::end))
            .route("/nodes", get(nodes::list))
            .with_state((app.clone(), Arc::clone(nodes))),
        None => Router::new(),
    };
    let model = Router::new()
        .route("/v1/chat/completions", inference(Route::ChatCompletions))
        .route("/v1/completions", inference(Route::Completions))
        .route("/v1/responses", inference(Route::Responses))
        .route("/v1/messages", inference(Route::Messages))
        .route("/v1/messages/count_tokens", inference(Route::CountTokens))
        .route(
            "/v1/models",
            get(|State(app): State<App>, request: Request| proxy::models(app, request)),
        );
    // Only this process recognizes a paired talk's base URL. A successor (including
    // an older binary) has no such route. Nesting removes the prefix before proxying.
    let paired = model.clone().with_state(App {
        paired: true,
        ..app.clone()
    });
    router
        .nest(&format!("/local/{}", app.shared.instance), paired)
        .merge(model)
        .route("/v1/events", post(events::post))
        .route("/metrics", get(ops::metrics))
        .route("/metrics/engine", get(ops::engine_metrics))
        .route("/health", get(|| async { "ok\n" }))
        .route("/ready", get(ops::ready))
        .fallback(
            |State(app): State<App>, method: Method, uri: Uri| async move {
                let message = format!("no such route: {}", request_line(&method, &uri));
                refuse(
                    &app,
                    Answer::new(StatusCode::NOT_FOUND, "not_found", message),
                )
            },
        )
        .method_not_allowed_fallback(
            |State(app): State<App>, method: Method, uri: Uri| async move {
                let line = request_line(&method, &uri);
                let message = format!("the route does not accept this method: {line}");
                let status = StatusCode::METHOD_NOT_ALLOWED;
                refuse(&app, Answer::new(status, "method_not_allowed", message))
            },
        )
        .with_state(app)
}

fn inference(route: Route) -> MethodRouter<App> {
    post(move |State(app): State<App>, request: Request| proxy::inference(app, route, request))
}

/// Refuses a request that no API route takes.
fn refuse(app: &App, answer: Answer) -> Response {
    Exchange::new(&app.shared.metrics, Route::Other).answer(answer)
}

/// The method and path of a request that matched no route: its `route` label is "other", so its error is the only
/// record of what it asked for. Long paths are cut.
fn request_line(method: &Method, uri: &Uri) -> String {
    const MAX_PATH: usize = 256;
    let path = uri.path();
    let shown = &path[..path.floor_char_boundary(MAX_PATH)];
    let cut = if shown.len() < path.len() { "…" } else { "" };
    format!("{method} {shown}{cut}")
}

/// The tenant of a control route's request, which only a trusted tenant may make: 403 for another, which may not
/// `action`.
fn trusted_tenant<'a>(
    app: &'a App,
    ex: &mut Exchange,
    headers: &HeaderMap,
    action: &str,
) -> Result<&'a Tenant, Answer> {
    let tenant = authenticate(app, ex, headers)?;
    if !tenant.trusted {
        let message = format!("only trusted tenants may {action}");
        return Err(Answer::new(
            StatusCode::FORBIDDEN,
            "untrusted_tenant",
            message,
        ));
    }
    Ok(tenant)
}

/// Reads a control route's body, the `what`, as an inference request's is read: by the interactive class's upload
/// deadline, and from the budget of the bodies the gateway holds, whose share is returned with it. A full budget's
/// answer says what to do `again`.
async fn read_control_body(
    app: &App,
    ex: &Exchange,
    body: Body,
    what: &str,
    again: &str,
) -> Result<(Bytes, BodyBytes), Answer> {
    let shared = &app.shared;
    let interactive = SloClass::Interactive;
    let limits = shared.config.class(interactive);
    let deadline = Deadlines::new(interactive, limits, ex.received).upload();
    let mut budget = shared.intake.body();
    let limit = shared.config.max_body_bytes;
    match body::read(body, limit, &mut budget, deadline).await {
        Ok(body) => Ok((body, budget)),
        Err(Unread::Invalid(answer)) => Err(answer),
        Err(Unread::Late(timeout)) => {
            let message = format!("the {what} did not arrive within {}", timeout.as_str());
            let status = StatusCode::REQUEST_TIMEOUT;
            Err(Answer::new(status, "upload_timeout", message))
        }
        Err(Unread::NoBudget) => {
            let message =
                format!("the gateway holds max_buffered_body_bytes of request bodies; {again}");
            let status = StatusCode::SERVICE_UNAVAILABLE;
            Err(Answer::new(status, "body_budget_exhausted", message))
        }
    }
}

/// Whether a request may read the metrics: on a TCP listener with the metrics key, and on a Unix socket, which its file
/// mode keeps private, without one.
fn may_read_metrics(app: &App, headers: &HeaderMap) -> Result<(), Answer> {
    let key = app.shared.config.metrics_key.as_ref();
    if app.private || key.is_some_and(|key| auth::is_metrics_key(headers, key)) {
        return Ok(());
    }
    let message = "missing or unknown metrics key";
    Err(Answer::new(
        StatusCode::UNAUTHORIZED,
        "invalid_api_key",
        message,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_lines_name_the_method_and_cut_long_paths() {
        let uri: Uri = "/prometheus/metrics?x=1".parse().unwrap();
        assert_eq!(request_line(&Method::GET, &uri), "GET /prometheus/metrics");
        let long: Uri = format!("/{}", "a".repeat(300)).parse().unwrap();
        let line = request_line(&Method::POST, &long);
        assert_eq!(line, format!("POST /{}…", "a".repeat(255)));
    }
}
