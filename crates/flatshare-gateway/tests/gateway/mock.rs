//! The mock engine: vLLM's routes on 127.0.0.1 or a Unix socket, answered as its [`Script`] says. It records what it
//! receives and when a response is dropped, and answers `/health` for the speech servers of a node as well.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::serve::{Listener, ListenerExt};
use bytes::Bytes;
use futures_util::stream;
use http::header::CONTENT_TYPE;
use http::{HeaderMap, StatusCode};
use http_body_util::BodyExt;
use tokio::net::{TcpListener, UnixListener};
use tokio::sync::{Semaphore, mpsc};

/// A request header that names the request, for [`Mock::tags`] and [`Mock::dropped`].
pub const TAG: &str = "x-mock-tag";
/// A request header that holds the answer until [`Mock::release`]: a JSON response's headers, or an event stream's
/// first chunk, as an engine holds them through a prefill.
pub const GATE: &str = "x-mock-gate";
/// A request header that asks for this status and a JSON error, at once.
pub const STATUS: &str = "x-mock-status";
/// The header the gateway's inference canary sends.
pub const CANARY: &str = "x-flatshare-canary";
pub const ONE_TOKEN: &str =
    r#"{"choices":[{"text":"o","finish_reason":"length"}],"usage":{"completion_tokens":1}}"#;

/// `/metrics`, as vLLM's exposition starts, with vLLM's content type.
pub const ENGINE_METRICS: &str = "# HELP vllm:num_requests_running Number of requests in model execution batches.\n\
    # TYPE vllm:num_requests_running gauge\n\
    vllm:num_requests_running{engine=\"0\",model_name=\"qwen\"} 0.0\n";
pub const ENGINE_METRICS_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

const JSON: &str = "application/json";
const EVENT_STREAM: &str = "text/event-stream";

/// How the engine answers an inference request.
#[derive(Clone, Debug)]
pub enum Script {
    Json(&'static str),
    /// `{}`, its response headers only after this delay.
    Slow(Duration),
    /// The chunks, with `gap` before each one after the first, and before a break.
    Stream {
        content_type: &'static str,
        chunks: Vec<Bytes>,
        gap: Duration,
        end: End,
    },
}

/// What follows a stream's last chunk.
#[derive(Clone, Copy, Debug)]
pub enum End {
    Clean,
    /// Nothing until the response is dropped, as from an engine still at work on its next token.
    Silence,
    /// The connection breaks, as a killed engine's does.
    Break,
}

impl Script {
    /// An event stream of `chunks`, `gap_ms` apart.
    pub fn sse(chunks: Vec<Bytes>, gap_ms: u64) -> Self {
        Self::stream(EVENT_STREAM, chunks, gap_ms, End::Clean)
    }

    /// An event stream that goes quiet after `chunks`.
    pub fn quiet(chunks: Vec<Bytes>) -> Self {
        Self::stream(EVENT_STREAM, chunks, 0, End::Silence)
    }

    /// An event stream that breaks off after `chunks`.
    pub fn broken(chunks: Vec<Bytes>) -> Self {
        Self::stream(EVENT_STREAM, chunks, 10, End::Break)
    }

    /// A JSON body that breaks off after `chunk`.
    pub fn broken_json(chunk: &'static str) -> Self {
        Self::stream(JSON, vec![Bytes::from(chunk)], 10, End::Break)
    }

    fn stream(content_type: &'static str, chunks: Vec<Bytes>, gap_ms: u64, end: End) -> Self {
        Self::Stream {
            content_type,
            chunks,
            gap: Duration::from_millis(gap_ms),
            end,
        }
    }
}

/// `n` server-sent events.
pub fn events(n: usize) -> Vec<Bytes> {
    (0..n)
        .map(|i| Bytes::from(format!("data: {{\"n\":{i}}}\n\n")))
        .collect()
}

/// A request the engine received.
#[derive(Clone, Debug)]
pub struct Recorded {
    pub path: String,
    headers: HeaderMap,
    body: Bytes,
}

impl Recorded {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(|value| value.to_str().unwrap())
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body).unwrap()
    }
}

struct Engine {
    script: Script,
    requests: Mutex<Vec<Recorded>>,
    /// The connections accepted, and how many of the next ones to close at once.
    connections: AtomicUsize,
    closing: AtomicUsize,
    healthy: AtomicBool,
    failing: AtomicBool,
    failing_canary: AtomicBool,
    /// The permits gated answers wait for, granted in the order they began to wait.
    gate: Semaphore,
    /// The requests the engine is working on, from their arrival to their response's end or drop, and the most at once.
    active: AtomicUsize,
    peak: AtomicUsize,
    dropped: mpsc::UnboundedSender<(Instant, Option<String>)>,
}

/// An in-process engine.
pub struct Mock {
    /// The gateway's `upstream` for it: `http://` and its address, or `unix:` and its socket's path.
    pub upstream: String,
    engine: Arc<Engine>,
    dropped: mpsc::UnboundedReceiver<(Instant, Option<String>)>,
}

impl Mock {
    /// An engine on 127.0.0.1.
    pub async fn start(script: Script) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream = format!("http://{}", listener.local_addr().unwrap());
        let listener = listener.tap_io(|tcp| {
            let _ = tcp.set_nodelay(true);
        });
        Self::serve(script, listener, upstream)
    }

    /// An engine on a new Unix socket.
    pub async fn start_unix(script: Script) -> Self {
        Self::start_unix_at(&super::common::socket_path(), script).await
    }

    /// An engine on the Unix socket `path`, as one that comes back on its socket.
    pub async fn start_unix_at(path: &Path, script: Script) -> Self {
        Self::serve(
            script,
            UnixListener::bind(path).unwrap(),
            unix_upstream(path),
        )
    }

    fn serve<L>(script: Script, listener: L, upstream: String) -> Self
    where
        L: Listener<Addr: std::fmt::Debug>,
    {
        let (dropped_tx, dropped) = mpsc::unbounded_channel();
        let engine = Arc::new(Engine {
            script,
            requests: Mutex::default(),
            connections: AtomicUsize::new(0),
            closing: AtomicUsize::new(0),
            healthy: AtomicBool::new(true),
            failing: AtomicBool::new(false),
            failing_canary: AtomicBool::new(false),
            gate: Semaphore::new(0),
            active: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            dropped: dropped_tx,
        });
        let app = Router::new()
            .route("/v1/chat/completions", post(answer))
            .route("/v1/completions", post(answer))
            .route("/v1/responses", post(answer))
            .route("/v1/messages", post(answer))
            .route("/v1/messages/count_tokens", post(answer))
            .route("/v1/models", get(models))
            .route(
                "/metrics",
                get(([(CONTENT_TYPE, ENGINE_METRICS_TYPE)], ENGINE_METRICS)),
            )
            .route("/health", get(health))
            .with_state(Arc::clone(&engine));
        let listener = Counting {
            listener,
            engine: Arc::clone(&engine),
        };
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self {
            upstream,
            engine,
            dropped,
        }
    }

    /// The connections it has accepted.
    pub fn connections(&self) -> usize {
        self.engine.connections.load(SeqCst)
    }

    /// Closes the next `n` connections as soon as it accepts them, before any answer: a connection that breaks on its
    /// way, or, for all of them, a killed engine behind a tunnel that still accepts.
    pub fn close_connections(&self, n: usize) {
        self.engine.closing.store(n, SeqCst);
    }

    pub fn set_healthy(&self, healthy: bool) {
        self.engine.healthy.store(healthy, SeqCst);
    }

    /// Answers every inference request 503 while `failing`, as an engine whose process lives but serves nothing.
    pub fn set_failing(&self, failing: bool) {
        self.engine.failing.store(failing, SeqCst);
    }

    /// Answers the gateway's canary 503, and the clients' requests as its script says.
    pub fn fail_the_canary(&self) {
        self.engine.failing_canary.store(true, SeqCst);
    }

    pub fn requests(&self) -> Vec<Recorded> {
        self.engine.requests.lock().unwrap().clone()
    }

    /// The canary's requests among them.
    pub fn canaries(&self) -> usize {
        let requests = self.requests();
        let canaries = requests.iter().filter(|r| r.header(CANARY).is_some());
        canaries.count()
    }

    pub fn last(&self) -> Recorded {
        self.requests()
            .pop()
            .expect("the engine received a request")
    }

    /// The tags of the requests received, in order of arrival.
    pub fn tags(&self) -> Vec<String> {
        let requests = self.requests();
        let tags = requests.iter().filter_map(|r| r.header(TAG));
        tags.map(str::to_owned).collect()
    }

    /// Waits until the engine has received `n` requests in all.
    pub async fn await_requests(&self, n: usize) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while self.requests().len() < n {
            let tags = self.tags();
            assert!(
                Instant::now() < deadline,
                "{n} requests at the engine: {tags:?}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// Lets `n` gated answers go on, the longest waiting first.
    pub fn release(&self, n: usize) {
        self.engine.gate.add_permits(n);
    }

    /// The most inference requests the engine worked on at once.
    pub fn peak(&self) -> usize {
        self.engine.peak.load(SeqCst)
    }

    /// When the next response, or a handler that has not answered yet, was dropped.
    pub async fn next_drop(&mut self) -> Instant {
        self.drop_signal().await.0
    }

    /// When the response of the request tagged `tag` was dropped; other requests' drops are skipped.
    pub async fn dropped(&mut self, tag: &str) -> Instant {
        loop {
            let (at, dropped) = self.drop_signal().await;
            if dropped.as_deref() == Some(tag) {
                return at;
            }
        }
    }

    async fn drop_signal(&mut self) -> (Instant, Option<String>) {
        tokio::time::timeout(Duration::from_secs(5), self.dropped.recv())
            .await
            .expect("the engine's response is dropped in time")
            .unwrap()
    }
}

pub fn unix_upstream(path: &Path) -> String {
    format!("unix:{}", PathBuf::from(path).display())
}

/// The engine's listener, which counts its connections and closes those it is told to.
struct Counting<L> {
    listener: L,
    engine: Arc<Engine>,
}

impl<L: Listener> Listener for Counting<L> {
    type Io = L::Io;
    type Addr = L::Addr;

    async fn accept(&mut self) -> (L::Io, L::Addr) {
        loop {
            let accepted = self.listener.accept().await;
            self.engine.connections.fetch_add(1, SeqCst);
            let closing = &self.engine.closing;
            if closing
                .fetch_update(SeqCst, SeqCst, |n| n.checked_sub(1))
                .is_err()
            {
                return accepted;
            }
        }
    }

    fn local_addr(&self) -> io::Result<L::Addr> {
        self.listener.local_addr()
    }
}

/// One request the engine works on, held by its response's body or by a handler that has not answered yet: it reports
/// when it is dropped.
struct Working {
    engine: Arc<Engine>,
    tag: Option<String>,
}

impl Working {
    fn new(engine: &Arc<Engine>, tag: Option<String>) -> Self {
        let active = engine.active.fetch_add(1, SeqCst) + 1;
        engine.peak.fetch_max(active, SeqCst);
        Self {
            engine: Arc::clone(engine),
            tag,
        }
    }
}

impl Drop for Working {
    fn drop(&mut self) {
        self.engine.active.fetch_sub(1, SeqCst);
        let _ = self.engine.dropped.send((Instant::now(), self.tag.take()));
    }
}

impl Engine {
    async fn pass_the_gate(&self) {
        self.gate.acquire().await.unwrap().forget();
    }

    async fn record(&self, request: Request) {
        let (parts, body) = request.into_parts();
        let body = body.collect().await.unwrap().to_bytes();
        self.requests.lock().unwrap().push(Recorded {
            path: parts.uri.path().to_owned(),
            headers: parts.headers,
            body,
        });
    }
}

async fn health(State(engine): State<Arc<Engine>>) -> StatusCode {
    if engine.healthy.load(SeqCst) {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn models(State(engine): State<Arc<Engine>>, request: Request) -> &'static str {
    engine.record(request).await;
    r#"{"object":"list","data":[{"id":"qwen","object":"model"}]}"#
}

async fn answer(State(engine): State<Arc<Engine>>, request: Request) -> Response {
    let headers = request.headers().clone();
    let header = |name| headers.get(name).map(|value| value.to_str().unwrap());
    let working = Working::new(&engine, header(TAG).map(str::to_owned));
    let gated = header(GATE).is_some();
    let canary = header(CANARY).is_some();
    let status = header(STATUS).map(|status| status.parse().unwrap());
    engine.record(request).await;
    let failing = engine.failing.load(SeqCst) || (canary && engine.failing_canary.load(SeqCst));
    if let Some(status) = status.or(failing.then_some(StatusCode::SERVICE_UNAVAILABLE)) {
        let error =
            r#"{"error":{"message":"the mock engine fails","type":"server_error","code":503}}"#;
        return (status, [(CONTENT_TYPE, JSON)], error).into_response();
    }
    match engine.script.clone() {
        // The canary asks for no stream.
        Script::Stream { .. } if canary => ([(CONTENT_TYPE, JSON)], ONE_TOKEN).into_response(),
        Script::Json(json) => {
            if gated {
                engine.pass_the_gate().await;
            }
            ([(CONTENT_TYPE, JSON)], json).into_response()
        }
        Script::Slow(delay) => {
            tokio::time::sleep(delay).await;
            ([(CONTENT_TYPE, JSON)], "{}").into_response()
        }
        Script::Stream {
            content_type,
            chunks,
            gap,
            end,
        } => {
            let gate = gated.then_some(engine);
            let body = stream::unfold(
                (chunks.into_iter(), working, gate, true),
                move |(mut chunks, working, gate, first)| async move {
                    let chunk = match (chunks.next(), end) {
                        (Some(chunk), _) => Ok(chunk),
                        (None, End::Clean) => return None,
                        (None, End::Silence) => std::future::pending().await,
                        // hyper then closes the connection without ending the body.
                        (None, End::Break) => Err(io::Error::other("the engine died")),
                    };
                    if !first {
                        tokio::time::sleep(gap).await;
                    } else if let Some(engine) = &gate {
                        engine.pass_the_gate().await;
                    }
                    Some((chunk, (chunks, working, gate, false)))
                },
            );
            ([(CONTENT_TYPE, content_type)], Body::from_stream(body)).into_response()
        }
    }
}
