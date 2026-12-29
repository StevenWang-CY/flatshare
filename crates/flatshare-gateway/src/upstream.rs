//! The gateway's side of an engine, or of a node's speech server: one pooled HTTP/1.1 client over TCP or a Unix socket,
//! and whether requests go to it.
//!
//! An engine starts ready. A request that finds it broken starts a probe of its `/health` ([`recover`]), and while that
//! fails, the engine is not ready: its requests get 503 at once, or go to another node.

use std::convert::Infallible;
use std::future::Future;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::response::Response;
use bytes::Bytes;
use http::header::CONTENT_TYPE;
use http::uri::{self, Authority, PathAndQuery, Scheme, Uri};
use http_body::{Frame, SizeHint};
use http_body_util::{BodyExt, Limited};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::{Builder, Client, ResponseFuture};
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::metrics::histogram::Histogram;
use tokio::net::UnixStream;
use tokio::sync::Mutex;
use tokio::time::MissedTickBehavior;

use crate::config::UpstreamAddr;
use crate::engine::Engine;

/// How often a broken engine is probed.
const RECOVERY_PROBE: Duration = Duration::from_secs(1);

#[derive(Debug)]
pub(crate) struct Upstream {
    pool: Pool,
    addr: UpstreamAddr,
    /// The authority of the requests' URIs: the engine's `host:port`, or `localhost` on a socket.
    authority: Authority,
    ready: AtomicBool,
    /// Whether [`recover`] runs.
    recovering: AtomicBool,
    /// 1 while it is ready.
    ready_gauge: Gauge,
    /// Completion time and result of the last readiness check.
    readiness: Mutex<Option<(Instant, bool)>>,
    /// Its node's name, for its log lines.
    node: Option<Arc<str>>,
}

/// One connection pool, keyed by the requests' authority; a socket's client connects every request to it.
#[derive(Debug)]
enum Pool {
    Tcp(Client<HttpConnector, UpstreamBody>),
    Unix(Client<UnixConnector, UpstreamBody>),
}

impl Pool {
    fn request(&self, request: http::Request<UpstreamBody>) -> ResponseFuture {
        match self {
            Self::Tcp(client) => client.request(request),
            Self::Unix(client) => client.request(request),
        }
    }
}

/// A paired connection must still reach both the socket and the process from the handshake.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Peer {
    pub pid: i32,
    pub socket: [u64; 2],
}

impl Peer {
    fn of(path: &Path, stream: &UnixStream) -> io::Result<Self> {
        let file = std::fs::metadata(path)?;
        let pid = stream
            .peer_cred()?
            .pid()
            .filter(|pid| *pid > 0)
            .ok_or_else(|| io::Error::other("no engine PID on the Unix connection"))?;
        Ok(Self {
            pid,
            socket: [file.dev(), file.ino()],
        })
    }

    pub async fn at(path: &Path) -> io::Result<Self> {
        Self::of(path, &UnixStream::connect(path).await?)
    }
}

/// Connections from before pairing or from an ordinary client must never enter the talk's pool.
#[derive(Clone, Debug)]
pub(crate) struct LocalEngine {
    pub peer: Peer,
    client: Client<UnixConnector, UpstreamBody>,
}

impl LocalEngine {
    pub fn new(path: &Path, peer: Peer, idle_timeout: Duration) -> Self {
        let client = builder(idle_timeout).build(UnixConnector(path.into(), Some(peer)));
        Self { peer, client }
    }
}

fn builder(idle_timeout: Duration) -> Builder {
    let mut builder = Client::builder(TokioExecutor::new());
    builder
        .pool_timer(TokioTimer::new())
        .pool_idle_timeout(idle_timeout);
    builder
}

/// Connects to one Unix socket whatever the URI.
#[derive(Clone, Debug)]
struct UnixConnector(Arc<Path>, Option<Peer>);

impl tower_service::Service<Uri> for UnixConnector {
    type Response = TokioIo<UnixStream>;
    type Error = io::Error;
    type Future = Pin<Box<dyn Future<Output = io::Result<TokioIo<UnixStream>>> + Send>>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _: Uri) -> Self::Future {
        let Self(path, paired) = self.clone();
        Box::pin(async move {
            let stream = UnixStream::connect(&*path).await?;
            if let Some(expected) = paired
                && Peer::of(&path, &stream)? != expected
            {
                return Err(io::Error::other("the paired engine has changed"));
            }
            Ok(TokioIo::new(stream))
        })
    }
}

impl Upstream {
    /// A client that keeps idle connections for `idle_timeout`.
    pub fn new(
        addr: UpstreamAddr,
        idle_timeout: Duration,
        ready_gauge: Gauge,
        node: Option<Arc<str>>,
    ) -> Self {
        let (pool, authority) = match &addr {
            UpstreamAddr::Tcp(authority) => {
                let mut connector = HttpConnector::new();
                connector.set_nodelay(true);
                (
                    Pool::Tcp(builder(idle_timeout).build(connector)),
                    authority.clone(),
                )
            }
            UpstreamAddr::Unix(path) => {
                let connector = UnixConnector(path.as_path().into(), None);
                let localhost = Authority::from_static("localhost");
                (
                    Pool::Unix(builder(idle_timeout).build(connector)),
                    localhost,
                )
            }
        };
        ready_gauge.set(1);
        Self {
            pool,
            addr,
            authority,
            ready: AtomicBool::new(true),
            recovering: AtomicBool::new(false),
            ready_gauge,
            readiness: Mutex::new(None),
            node,
        }
    }

    pub fn addr(&self) -> &UpstreamAddr {
        &self.addr
    }

    /// Whether requests go to it.
    pub fn ready(&self) -> bool {
        self.ready.load(Ordering::Relaxed)
    }

    /// Records whether its `/health` answers, and returns whether that changed.
    fn set_ready(&self, ready: bool) -> bool {
        self.ready_gauge.set(i64::from(ready));
        if self.ready.swap(ready, Ordering::Relaxed) == ready {
            return false;
        }
        let node = self.node.as_deref();
        if ready {
            tracing::info!(node, "the upstream is ready again: its /health answers");
        } else if node.is_some() {
            tracing::warn!(
                node,
                "the node's engine is not ready: a request found it broken and its /health does not answer; it \
                 takes no requests until it does"
            );
        } else {
            tracing::warn!(
                "the upstream is not ready: a request found it broken and its /health does not answer; requests \
                 are answered 503 until it does"
            );
        }
        true
    }

    /// Whether the caller, whose request found the engine broken, is to start its probe ([`recover`]): false while
    /// one runs.
    pub fn start_recovery(&self) -> bool {
        !self.recovering.swap(true, Ordering::AcqRel)
    }

    /// The URI of `path_and_query` on the engine.
    pub fn uri(&self, path_and_query: PathAndQuery) -> Uri {
        let mut parts = uri::Parts::default();
        parts.scheme = Some(Scheme::HTTP);
        parts.authority = Some(self.authority.clone());
        parts.path_and_query = Some(path_and_query);
        Uri::from_parts(parts).expect("a scheme, an authority and a path form a valid URI")
    }

    /// Sends a request on a pooled connection; the future completes with the response headers.
    pub fn request(&self, mut request: http::Request<UpstreamBody>) -> ResponseFuture {
        if let Some(local) = request.extensions_mut().remove::<LocalEngine>() {
            return local.client.request(request);
        }
        self.pool.request(request)
    }

    fn get(&self, path: &'static str) -> ResponseFuture {
        let request = http::Request::get(self.uri(PathAndQuery::from_static(path)))
            .body(UpstreamBody::empty())
            .expect("a GET with a valid URI is a valid request");
        self.request(request)
    }

    /// The engine's own `GET /metrics`, read in full within `timeout`, with its status and content type.
    pub async fn metrics(&self, timeout: Duration) -> Result<Response, String> {
        // vLLM's exposition with its KV cache histograms is a few hundred kilobytes.
        const LIMIT: usize = 16 << 20;
        let read = async {
            let response = self
                .get("/metrics")
                .await
                .map_err(|err| format!("the engine's /metrics failed: {}", causes(&err)))?;
            let (parts, body) = response.into_parts();
            let body = Limited::new(body, LIMIT)
                .collect()
                .await
                .map_err(|err| format!("cannot read the engine's /metrics: {err}"))?;
            Ok::<_, String>((parts, body.to_bytes()))
        };
        let (parts, body) = tokio::time::timeout(timeout, read)
            .await
            .map_err(|_| format!("the engine's /metrics did not answer within {timeout:?}"))??;
        let mut response = Response::new(Body::from(body));
        *response.status_mut() = parts.status;
        if let Some(content_type) = parts.headers.get(CONTENT_TYPE) {
            response
                .headers_mut()
                .insert(CONTENT_TYPE, content_type.clone());
        }
        Ok(response)
    }

    /// Whether the engine's `/health` answers with success within `timeout`.
    pub async fn healthy(&self, timeout: Duration) -> bool {
        matches!(
            tokio::time::timeout(timeout, self.get("/health")).await,
            Ok(Ok(response)) if response.status().is_success()
        )
    }

    /// Whether its `/health` has answered within `window`, or does now, within as long. Concurrent calls share one
    /// probe and its result, and a call after a failure asks again at once.
    pub async fn answers(&self, window: Duration) -> bool {
        let asked = Instant::now();
        let Ok(mut last) = tokio::time::timeout(window, self.readiness.lock()).await else {
            return false;
        };
        if let Some((at, ok)) = *last
            && (at >= asked || (ok && at.elapsed() < window))
        {
            return ok;
        }
        let ok = self.healthy(window.saturating_sub(asked.elapsed())).await;
        *last = Some((Instant::now(), ok));
        ok
    }
}

/// Probes an engine's `/health` after a request found it broken: at once, and every [`RECOVERY_PROBE`] until it
/// answers. Only a failed probe makes the engine not ready, so a connection that broke on an engine that serves turns
/// no request away.
pub(crate) async fn recover(engine: Weak<Engine>) {
    let mut ticks = tokio::time::interval(RECOVERY_PROBE);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        ticks.tick().await;
        let Some(engine) = engine.upgrade() else {
            return;
        };
        let upstream = &engine.upstream;
        if upstream.healthy(RECOVERY_PROBE).await {
            upstream.recovering.store(false, Ordering::Release);
            if upstream.set_ready(true) {
                engine.changed.notify_waiters();
            }
            return;
        }
        if upstream.set_ready(false) {
            engine.changed.notify_waiters();
        }
    }
}

/// An error and its causes, outermost first: `client error (Connect): Connection refused (os error 111)`.
pub(crate) fn causes(err: &(dyn std::error::Error + 'static)) -> String {
    let mut message = err.to_string();
    let mut source = err.source();
    while let Some(cause) = source {
        message.push_str(&format!(": {cause}"));
        source = cause.source();
    }
    message
}

/// The body of an upstream request. hyper first polls it as it writes the request to a pooled connection, which is
/// where the gateway's overhead for the request ends.
#[derive(Debug)]
pub(crate) struct UpstreamBody {
    data: Option<Bytes>,
    sent: Option<(Instant, Histogram)>,
}

impl UpstreamBody {
    /// The body `data`, whose first poll observes in `overhead` the time since `start`.
    pub fn new(data: Bytes, start: Instant, overhead: Histogram) -> Self {
        Self {
            data: Some(data),
            sent: Some((start, overhead)),
        }
    }

    pub fn empty() -> Self {
        Self {
            data: None,
            sent: None,
        }
    }

    /// The body of a request of the gateway's own, which times nothing.
    pub fn plain(data: Bytes) -> Self {
        Self {
            data: Some(data),
            sent: None,
        }
    }

    /// The same bytes, for a second attempt: the first one observed the overhead.
    pub fn again(&self) -> Self {
        Self {
            data: self.data.clone(),
            sent: None,
        }
    }
}

impl http_body::Body for UpstreamBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        if let Some((received, overhead)) = self.sent.take() {
            overhead.observe(received.elapsed().as_secs_f64());
        }
        Poll::Ready(self.data.take().map(|data| Ok(Frame::data(data))))
    }

    fn is_end_stream(&self) -> bool {
        self.data.is_none()
    }

    fn size_hint(&self) -> SizeHint {
        SizeHint::with_exact(self.data.as_ref().map_or(0, |data| data.len() as u64))
    }
}
