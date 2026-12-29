//! The proxy path. [`prepare`] takes an inference request from its headers to where it may go upstream, and
//! [`forward`] sends it and relays the response ([`crate::relay`]). A step that refuses a request returns its
//! [`Answer`].

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::Request;
use axum::response::Response;
use bytes::Bytes;
use flatshare_proto::SloClass;
use http::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use http::uri::PathAndQuery;
use http::{StatusCode, Version};
use http_body_util::BodyExt;
use hyper::body::Incoming;

use crate::answer::Answer;
use crate::auth::Tenant;
use crate::body::{self, Unread, cap_reply};
use crate::bounds::Bounds;
use crate::deadline::{Deadlines, Phase, Timeout};
use crate::drain::Cut;
use crate::engine::Engine;
use crate::exchange::Exchange;
use crate::harness::Ticket;
use crate::intake::Refused;
use crate::nodes::{Asked, Nodes};
use crate::relay::Relay;
use crate::sanitize::{
    REQUEST_ID, resolve_class, resolve_session, sanitize_headers, set_engine_headers,
    strip_hop_by_hop,
};
use crate::sessions::Key;
use crate::state::{App, Engines};
use crate::types::{Outcome, Route, UpstreamError};
use crate::upstream::{UpstreamBody, causes};
use crate::usage::Scanner;

/// A request that may go upstream.
struct Ready {
    request: http::Request<UpstreamBody>,
    engine: Arc<Engine>,
    deadlines: Deadlines,
    cut: Cut,
    /// Its place at the admission point.
    ticket: Option<Ticket>,
}

/// The inference routes: `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages` and
/// `/v1/messages/count_tokens`.
pub(crate) async fn inference(app: App, route: Route, request: Request) -> Response {
    let mut ex = Exchange::new(&app.shared.metrics, route);
    match prepare(&app, &mut ex, route, request).await {
        Ok(ready) => forward(&app, ex, ready).await,
        Err(answer) => ex.answer(answer),
    }
}

/// `GET /v1/models`: authenticated and sanitized, with no session or class.
pub(crate) async fn models(app: App, request: Request) -> Response {
    let mut ex = Exchange::new(&app.shared.metrics, Route::Models);
    match prepare_models(&app, &mut ex, request) {
        Ok(ready) => forward(&app, ex, ready).await,
        Err(answer) => ex.answer(answer),
    }
}

/// The tenant of a request, recorded in `ex`; 401 without a known API key on a listener without a tenant.
pub(crate) fn authenticate<'a>(
    app: &'a App,
    ex: &mut Exchange,
    headers: &HeaderMap,
) -> Result<&'a Tenant, Answer> {
    let tenants = &app.shared.tenants;
    let Some(tenant) = tenants.authenticate(headers, app.listener_tenant) else {
        let message = "missing or unknown API key";
        return Err(Answer::new(
            StatusCode::UNAUTHORIZED,
            "invalid_api_key",
            message,
        ));
    };
    ex.belongs_to(tenant);
    Ok(tenant)
}

/// The gateway's one engine, while its requests go to it.
fn ready(engine: &Arc<Engine>) -> Result<Arc<Engine>, Answer> {
    if engine.upstream.ready() {
        return Ok(Arc::clone(engine));
    }
    let message =
        "the engine is not ready: a request found it broken and its /health has not answered since";
    Err(Answer::unavailable(
        "upstream_not_ready",
        Outcome::NotReady,
        message,
    ))
}

async fn prepare(
    app: &App,
    ex: &mut Exchange,
    route: Route,
    request: Request,
) -> Result<Ready, Answer> {
    let shared = &app.shared;
    let config = &shared.config;
    let (mut parts, body) = request.into_parts();
    let tenant = authenticate(app, ex, &parts.headers)?;
    let inputs = sanitize_headers(&mut parts.headers, tenant, &shared.metrics);
    let (class, clamped) = resolve_class(tenant, inputs.class.as_ref()).map_err(|unknown| {
        Answer::new(
            StatusCode::BAD_REQUEST,
            "invalid_class",
            unknown.to_string(),
        )
    })?;
    if clamped {
        shared.metrics.class_clamped();
    }
    let limits = config.class(class);
    ex.classify(class, limits);
    let deadlines = Deadlines::new(class, limits, ex.received);
    let mut cut = shared.drain.cut_for(Some(class));

    // The intake's bounds, before a byte of the body is read: a refused request costs neither memory nor a wait.
    let refused = |refused| shared.intake.answer(refused, tenant, class);
    let mut permit = shared.intake.admit(tenant, class).map_err(refused)?;
    let body = body::read(
        body,
        config.max_body_bytes,
        &mut permit.body,
        deadlines.upload(),
    )
    .await
    .map_err(|unread| match unread {
        Unread::Invalid(answer) => answer,
        Unread::NoBudget => refused(Refused::BodyBytes),
        Unread::Late(timeout) => deadlines.answer(Phase::Upload, timeout),
    })?;
    ex.permit = Some(permit);
    // The gateway's overhead starts here: until its body is in, a request waits on its client.
    let read = Instant::now();
    shared.metrics.request_body(route, read - ex.received);

    let signals = config.engine.priority;
    let priority = signals.body.then(|| class.engine_priority());
    let bounds = Bounds {
        route,
        cap: limits.max_reply_tokens,
        max_choices: config.max_choices,
    };
    let body = body::rewrite(&body, &tenant.cache_salt, priority, bounds, &shared.metrics)?;
    let mut json = body.json;
    let (session, named) = resolve_session(tenant, &inputs, body.prompt_cache_key.as_deref());
    set_engine_headers(&mut parts.headers, &session, class, &ex.id, signals);
    let content_type = HeaderValue::from_static("application/json");
    parts.headers.insert(CONTENT_TYPE, content_type);
    let session = &*ex.session.insert(session);

    // Where it goes, and when: once the admission point admits it, if there is one, or once the session's node takes
    // it, which holds agents' requests back while it carries another node's calls. The time it waits is not overhead.
    let mut ticket = None;
    let engine = match &shared.engines {
        Engines::One(engine) => {
            let engine = ready(engine)?;
            ex.engine = Some(Arc::clone(&engine));
            if let Some(admission) = &shared.admission {
                let arrived = Instant::now();
                ticket = admission
                    .admit(tenant, class, session, json.len(), &deadlines, &mut cut)
                    .await
                    .inspect_err(|_| ex.admission_wait = Some(arrived.elapsed()))?;
                ex.admission_wait = Some(ticket.as_ref().map_or(Duration::ZERO, |t| t.waited));
            }
            engine
        }
        Engines::Nodes(nodes) => {
            let asked = Asked {
                session: named.then(|| Key::new(tenant, session)),
                class,
                trusted: tenant.trusted,
            };
            let placed = nodes.request(asked);
            let mut placed = placed.map_err(|unplaced| unplaced.answer(class))?;
            let arrived = Instant::now();
            let held = nodes
                .hold(&mut placed, &deadlines, &mut cut)
                .await
                .inspect_err(|_| ex.admission_wait = Some(arrived.elapsed()))?;
            ex.admission_wait = (!held.is_zero()).then_some(held);
            let engine = Arc::clone(&placed.node.engine);
            ex.place_on(placed);
            engine
        }
    };
    if let Some(ticket) = &ticket {
        ex.harness.deferred = ticket.deferred;
        ex.harness.aged = ticket.aged;
        if let Some(cap) = ticket.reply_cap {
            json = cap_reply(&json, bounds, cap);
            ex.harness.degraded = true;
        }
    }
    let start = read + ex.admission_wait.unwrap_or_default();
    let body = UpstreamBody::new(json, start, shared.metrics.overhead(route));
    Ok(Ready {
        request: http::Request::from_parts(parts, body),
        engine,
        deadlines,
        cut,
        ticket,
    })
}

fn prepare_models(app: &App, ex: &mut Exchange, request: Request) -> Result<Ready, Answer> {
    let shared = &app.shared;
    let (mut parts, _) = request.into_parts();
    let tenant = authenticate(app, ex, &parts.headers)?;
    sanitize_headers(&mut parts.headers, tenant, &shared.metrics);
    parts.headers.insert(REQUEST_ID.clone(), ex.id.clone());
    let engine = match &shared.engines {
        Engines::One(engine) => ready(engine)?,
        // Any available node's: the nodes serve one model.
        Engines::Nodes(nodes) => nodes.any().cloned().ok_or_else(|| {
            let message = "no node is healthy; ask again";
            Answer::unavailable("no_healthy_node", Outcome::NotReady, message)
        })?,
    };
    // A model list has no class, and the interactive class's deadlines.
    let interactive = SloClass::Interactive;
    let limits = shared.config.class(interactive);
    Ok(Ready {
        request: http::Request::from_parts(parts, UpstreamBody::empty()),
        engine,
        deadlines: Deadlines::new(interactive, limits, ex.received),
        cut: shared.drain.cut_for(None),
        ticket: None,
    })
}

/// Sends the request upstream and relays the response.
async fn forward(app: &App, mut ex: Exchange, ready: Ready) -> Response {
    let Ready {
        mut request,
        engine,
        deadlines,
        mut cut,
        mut ticket,
    } = ready;
    let shared = &app.shared;
    aim(&mut request, &engine);
    *request.version_mut() = Version::HTTP_11;
    request.extensions_mut().clear();
    if app.paired {
        let Some(local) = shared.local.get() else {
            return ex.answer(Answer::new(
                StatusCode::CONFLICT,
                "not_paired",
                "this gateway has no paired engine",
            ));
        };
        request.extensions_mut().insert(local.clone());
    }
    ex.admit(ticket.is_some());
    // A request that the drain's cut ends before its response is dropped, as is a shed one or one whose deadline
    // passes: that closes its connection, which aborts the engine's work.
    let sent = tokio::select! {
        biased;
        () = cut.passed() => Err(Failure::Refused(cut.answer())),
        sent = send(shared.nodes(), &mut ex, &engine, request, &deadlines, ticket.as_mut()) => sent,
    };
    let Sent { response, first } = match sent {
        Ok(sent) => sent,
        Err(Failure::Refused(answer)) => return ex.answer(answer),
        Err(Failure::Late(timeout)) => {
            shared.metrics.upstream_error(UpstreamError::Timeout);
            return ex.answer(deadlines.answer(Phase::Upstream, timeout));
        }
        Err(Failure::Broken(kind, message)) => {
            // The engine is probed until it answers, and its requests go to another node or get 503 meanwhile. After a
            // retry it is the second node's.
            let placed = ex.placed.as_ref();
            placed
                .map_or(&engine, |placed| &placed.node.engine)
                .found_broken();
            shared.metrics.upstream_error(kind);
            let status = StatusCode::BAD_GATEWAY;
            return ex.answer(Answer::new(status, "upstream_unavailable", message));
        }
    };

    let (mut parts, upstream) = response.into_parts();
    strip_hop_by_hop(&mut parts.headers);
    ex.decorate(&mut parts.headers);
    ex.status = Some(parts.status);
    let relay = Relay {
        upstream,
        scanner: Scanner::for_content_type(parts.headers.get(CONTENT_TYPE)),
        ex,
        deadlines,
        cut,
        ticket,
        stall_timeout: shared.config.stall_timeout,
    };
    let body = relay.start(first, shared.config.stream_buffer_frames);
    Response::from_parts(parts, body)
}

/// Points a request at `engine`.
fn aim(request: &mut http::Request<UpstreamBody>, engine: &Engine) {
    let path = request.uri().path_and_query().cloned();
    let path = path.unwrap_or_else(|| PathAndQuery::from_static("/"));
    *request.uri_mut() = engine.upstream.uri(path);
}

/// The same request, for a second attempt.
fn again(request: &http::Request<UpstreamBody>) -> http::Request<UpstreamBody> {
    let mut again = http::Request::new(request.body().again());
    *again.method_mut() = request.method().clone();
    *again.uri_mut() = request.uri().clone();
    *again.version_mut() = request.version();
    *again.headers_mut() = request.headers().clone();
    // Only the paired engine survives the clearing of inbound extensions in forward.
    *again.extensions_mut() = request.extensions().clone();
    again
}

/// A response, and its first body frame if it was read before the client was answered.
struct Sent {
    response: http::Response<Incoming>,
    first: Option<Bytes>,
}

impl Sent {
    /// Records in `ex` that the response began, if its first frame was read.
    fn recorded(self, ex: &mut Exchange) -> Self {
        if self.first.is_some() {
            ex.status = Some(self.response.status());
            ex.began();
        }
        self
    }
}

/// Why a request has no response to relay.
enum Failure {
    /// The engine broke: no connection, or a response that broke off before its first frame (502).
    Broken(UpstreamError, String),
    /// The engine is slow: a deadline passed (504).
    Late(Timeout),
    /// The gateway gave the request up.
    Refused(Answer),
}

/// Sends a request in the way that its admission policy or its node allows.
async fn send(
    nodes: Option<&Arc<Nodes>>,
    ex: &mut Exchange,
    engine: &Arc<Engine>,
    request: http::Request<UpstreamBody>,
    deadlines: &Deadlines,
    ticket: Option<&mut Ticket>,
) -> Result<Sent, Failure> {
    match (ticket, nodes) {
        (Some(ticket), _) if ticket.preemptible() => {
            resubmitting(ex, engine, request, deadlines, ticket).await
        }
        (Some(ticket), _) if ticket.sheddable() => tokio::select! {
            sent = attempt(engine, request, deadlines) => sent,
            () = ticket.shed() => Err(Failure::Refused(Answer {
                outcome: Outcome::Shed,
                ..Answer::new(
                    StatusCode::TOO_MANY_REQUESTS,
                    "shed",
                    "shed by the admission policy to make room for a stricter class",
                )
            })),
        },
        // Only where another node could take it.
        (_, Some(nodes)) if ex.class == Some(SloClass::Realtime) && nodes.list.len() > 1 => {
            retrying(ex, nodes, engine, request, deadlines).await
        }
        _ => attempt(engine, request, deadlines).await,
    }
}

/// Sends a request and waits for its response headers.
async fn attempt(
    engine: &Engine,
    request: http::Request<UpstreamBody>,
    deadlines: &Deadlines,
) -> Result<Sent, Failure> {
    let (deadline, timeout) = deadlines.headers(Instant::now());
    let response = engine.upstream.request(request);
    match tokio::time::timeout_at(deadline.into(), response).await {
        Ok(Ok(response)) => Ok(Sent {
            response,
            first: None,
        }),
        Ok(Err(err)) => {
            let kind = if err.is_connect() {
                UpstreamError::Connect
            } else {
                UpstreamError::Request
            };
            let message = format!("upstream request failed: {}", causes(&err));
            Err(Failure::Broken(kind, message))
        }
        Err(_) => Err(Failure::Late(timeout)),
    }
}

/// Sends a request and reads its response to the first body frame, or to the end of a body without one.
async fn first_frame(
    engine: &Engine,
    request: http::Request<UpstreamBody>,
    deadlines: &Deadlines,
) -> Result<Sent, Failure> {
    let mut sent = attempt(engine, request, deadlines).await?;
    let (deadline, timeout) = deadlines.first_frame();
    let body = sent.response.body_mut();
    let first = async {
        loop {
            match body.frame().await {
                Some(Ok(frame)) => match frame.into_data() {
                    Ok(data) => break Ok(Some(data)),
                    Err(_) => continue,
                },
                Some(Err(_)) => {
                    let message = "the upstream response broke off before its first byte";
                    break Err(Failure::Broken(UpstreamError::Body, message.into()));
                }
                None => break Ok(None),
            }
        }
    };
    sent.first = match tokio::time::timeout_at(deadline.into(), first).await {
        Ok(first) => first?,
        Err(_) => return Err(Failure::Late(timeout)),
    };
    Ok(sent)
}

/// Sends a realtime request placed on a node, and once more on another node if the first one fails before its first
/// body frame. The client has seen nothing of the first attempt, whose deadlines hold for both. A request whose first
/// content reached the client is never sent again, so that a voice reply is never a second generation appended to
/// half-delivered audio. A slow engine is no failure: a deadline ends the request.
async fn retrying(
    ex: &mut Exchange,
    nodes: &Arc<Nodes>,
    engine: &Arc<Engine>,
    request: http::Request<UpstreamBody>,
    deadlines: &Deadlines,
) -> Result<Sent, Failure> {
    let mut second = again(&request);
    let mut sent = first_frame(engine, request, deadlines).await;
    if matches!(sent, Err(Failure::Broken(..)))
        && let Some(placed) = &ex.placed
    {
        engine.found_broken();
        // With no other node to take it, the client gets the failure.
        if let Ok(moved) = nodes.retry(placed) {
            let engine = Arc::clone(&moved.node.engine);
            ex.place_on(moved);
            ex.retries += 1;
            aim(&mut second, &engine);
            sent = first_frame(&engine, second, deadlines).await;
        }
    }
    Ok(sent?.recorded(ex))
}

/// Sends a request that preempt-resubmit may preempt, and holds its response back until the first body frame. A
/// preemption before that frame drops the attempt, and the request goes again once it is admitted again, within its own
/// deadlines.
async fn resubmitting(
    ex: &mut Exchange,
    engine: &Arc<Engine>,
    request: http::Request<UpstreamBody>,
    deadlines: &Deadlines,
    ticket: &mut Ticket,
) -> Result<Sent, Failure> {
    let copy = again(&request);
    let mut request = request;
    loop {
        tokio::select! {
            sent = first_frame(engine, request, deadlines) => {
                let sent = sent?;
                // A frame that arrives as the request is preempted belongs to the dropped attempt.
                if sent.first.is_none() || ticket.first_byte() {
                    return Ok(sent.recorded(ex));
                }
            }
            () = ticket.preempted() => {}
        }
        let readmitted = ticket.readmitted(deadlines).await;
        readmitted.map_err(Failure::Refused)?;
        ex.harness.resubmits += 1;
        request = again(&copy);
    }
}
