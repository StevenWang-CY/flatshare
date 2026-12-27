//! `POST /v1/events`: lifecycle events from trusted tenants ([`crate::events`]).

use axum::extract::{Request, State};
use axum::response::Response;
use http::StatusCode;
use serde_json::Value;

use super::{read_control_body, trusted_tenant};
use crate::answer::Answer;
use crate::events::parse;
use crate::exchange::Exchange;
use crate::state::App;
use crate::types::Route;

/// One event object or an array of them: 202 `{"accepted": n, "duplicates": m}`. A batch is validated in full before
/// any of it is recorded.
pub(crate) async fn post(State(app): State<App>, request: Request) -> Response {
    let mut ex = Exchange::new(&app.shared.metrics, Route::Events);
    let answer = ingest(&app, &mut ex, request).await;
    ex.respond(answer)
}

async fn ingest(
    app: &App,
    ex: &mut Exchange,
    request: Request,
) -> Result<(StatusCode, Value), Answer> {
    let shared = &app.shared;
    let tenant = trusted_tenant(app, ex, request.headers(), "post lifecycle events")?;
    let again = "send the events again";
    let (body, _held) = read_control_body(app, ex, request.into_body(), "events", again).await?;
    let events = parse(&body)
        .map_err(|message| Answer::new(StatusCode::BAD_REQUEST, "invalid_event", message))?;
    let admit = |fresh: &[_]| shared.lifecycle(tenant, fresh);
    let counts = shared
        .events
        .ingest(&tenant.name, events, &shared.metrics, admit);
    let (accepted, duplicates) = counts;
    let body = serde_json::json!({"accepted": accepted, "duplicates": duplicates});
    Ok((StatusCode::ACCEPTED, body))
}
