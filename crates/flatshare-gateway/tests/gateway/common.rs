//! The test harness: a gateway on ephemeral listeners in front of mock engines, and its HTTP/1.1 clients.

use std::error::Error;
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use flatshare_gateway::handover::Stopped;
use flatshare_gateway::{Config, Inherited, ListenAddr, MetricsReader, Server};
use http::{HeaderMap, Response, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::client::conn::http1::{self, SendRequest};
use hyper_util::rt::TokioIo;
use sha2::{Digest, Sha256};
use tokio::net::{TcpStream, UnixStream};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

pub use crate::mock::*;

pub const AGENTS_KEY: &str = "agents-key";
pub const AGENTS_AUTH: (&str, &str) = ("authorization", "Bearer agents-key");
pub const BENCH_AUTH: (&str, &str) = ("authorization", "Bearer bench-key");
/// The metrics key of every test gateway, which `GET /metrics` asks for on its TCP listener.
pub const METRICS_AUTH: (&str, &str) = ("authorization", "Bearer metrics-key");
pub const INTERACTIVE: (&str, &str) = ("x-flatshare-class", "interactive");

/// Cache salts under the test gateways' secret: the first 32 hex digits of
/// `printf <tenant> | openssl dgst -sha256 -mac HMAC -macopt hexkey:000102...1f`.
pub const AGENTS_SALT: &str = "3c112a3140ece6fbba30769936c5f17f";
pub const BENCH_SALT: &str = "770212abeff38f7d5eb73f9c614f45e6";
pub const VOICE_SALT: &str = "b9d705094e95b446146e3c5671bc3c6d";

pub const COMPLETIONS: &str = "/v1/chat/completions";
pub const CHAT: &str = r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}]}"#;

/// The key of a `[[nodes]]` entry with both roles whose agents run without a bound, which it must say.
pub const UNBOUNDED: &str = "max_agents = \"unbounded\"";
/// Nodes judged every 20 ms, two checks making one unhealthy and two healthy again. Further keys may follow.
pub const PLACEMENT: &str = "[placement]\nhealth_interval_s = 0.02\nhealth_timeout_s = 0.5\nunhealthy_after = 2\n\
                             healthy_after = 2\n";

/// The listener `tcp` of a gateway that binds a port of its own.
pub const ANY_PORT: &str = "127.0.0.1:0";

/// A Unix socket's path unique to this process and call, in a directory only this user can enter, short enough for
/// `sun_path`. The directory, one for all of the user's test runs, stays.
pub fn socket_path() -> PathBuf {
    static DIR: LazyLock<PathBuf> = LazyLock::new(|| {
        let user = nix::unistd::Uid::effective();
        let dir = std::env::temp_dir().join(format!("flatshare-gw-sockets-{user}"));
        let _ = std::fs::DirBuilder::new().mode(0o700).create(&dir);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        remove_left_by_ended_processes(&dir);
        dir
    });
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    DIR.join(format!("gw-{}-{n}.sock", std::process::id()))
}

/// Removes the sockets (`gw-PID-N.sock`) of test processes that no longer run: those bound in systemd's place, which
/// stay after the gateway stops, and those of a gateway that did not stop.
fn remove_left_by_ended_processes(dir: &Path) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let name = entry.file_name().into_string().unwrap_or_default();
        let pid = name.split('-').nth(1).and_then(|pid| pid.parse().ok());
        let ended = pid.is_some_and(|pid| {
            nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None)
                == Err(nix::errno::Errno::ESRCH)
        });
        if ended {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// A secret's file, mode 600, written anew by each test process.
fn secret_file(name: &str, secret: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let staged = path.with_extension(std::process::id().to_string());
    std::fs::write(&staged, format!("{secret}\n")).unwrap();
    std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(0o600)).unwrap();
    std::fs::rename(&staged, &path).unwrap();
    path
}

pub fn key_digest(key: &str) -> String {
    let digest = Sha256::digest(key);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The test configuration on the listeners `tcp` and `socket`. Its tenants are `voice` (trusted, realtime, keyless on
/// the socket), `agents` (trusted, background, at most interactive) and `bench` (untrusted, interactive). `top` holds
/// the upstream or the nodes, and what else a test sets. The canary is off unless `top` sets it: the engine would get
/// requests that no test sent.
pub fn config_toml(tcp: &str, socket: &Path, top: &str) -> String {
    static SALT: LazyLock<PathBuf> = LazyLock::new(|| {
        let bytes: String = (0..32).map(|byte| format!("{byte:02x}")).collect();
        secret_file("cache-salt-secret", &bytes)
    });
    static METRICS: LazyLock<PathBuf> = LazyLock::new(|| secret_file("metrics-key", "metrics-key"));
    let canary = if top.contains("[canary]") {
        ""
    } else {
        "[canary]\nenabled = false"
    };
    format!(
        r#"log_level = "debug"
cache_salt_secret_file = "{salt}"
metrics_key_file = "{metrics}"
{top}
{canary}

[[listen]]
tcp = "{tcp}"

[[listen]]
unix = "{socket}"
tenant = "voice"

[tenants.voice]
trusted = true
default_class = "realtime"

[tenants.agents]
keys_sha256 = ["{agents}"]
trusted = true
default_class = "background"
max_class = "interactive"

[tenants.bench]
keys_sha256 = ["{bench}"]
default_class = "interactive"
"#,
        socket = socket.display(),
        salt = SALT.display(),
        metrics = METRICS.display(),
        agents = key_digest(AGENTS_KEY),
        bench = key_digest("bench-key"),
    )
}

/// The same, read, on a port of its own.
pub fn config(socket: &Path, top: &str) -> Config {
    let toml = config_toml(ANY_PORT, socket, top);
    Config::from_toml(&toml).unwrap_or_else(|err| panic!("{err}\n{toml}"))
}

/// A GPU node: its engine and its speech servers, mocks each.
pub struct TestNode {
    pub name: &'static str,
    pub engine: Mock,
    pub stt: Mock,
    pub tts: Mock,
}

impl TestNode {
    pub async fn start(name: &'static str, script: Script) -> Self {
        Self {
            name,
            engine: Mock::start(script).await,
            stt: Mock::start(Script::Json("{}")).await,
            tts: Mock::start(Script::Json("{}")).await,
        }
    }

    /// Its `[[nodes]]` entry, with `keys` added.
    pub fn toml(&self, keys: &str) -> String {
        format!(
            "[[nodes]]\nname = \"{}\"\nupstream = \"{}\"\nstt = \"{}\"\ntts = \"{}\"\n{keys}\n",
            self.name, self.engine.upstream, self.stt.upstream, self.tts.upstream
        )
    }

    /// The clients' requests its engine received.
    pub fn requests(&self) -> usize {
        self.engine.requests().len() - self.engine.canaries()
    }
}

/// Where a test client connects.
#[derive(Clone, Debug)]
pub enum Target {
    Tcp(SocketAddr),
    Unix(PathBuf),
}

/// A gateway serving a TCP port of its own and a Unix socket whose tenant is `voice`.
pub struct Gateway {
    pub tcp: Target,
    pub unix: Target,
    /// Its metrics, read in process: during a drain no listener takes a request.
    pub exposition: MetricsReader,
    shutdown: Option<oneshot::Sender<()>>,
    done: JoinHandle<()>,
}

impl Gateway {
    /// A gateway of the engine `mock`, with `top` added to the configuration.
    pub async fn start(mock: &Mock, top: &str) -> Self {
        Self::start_upstream(&mock.upstream, top).await
    }

    pub async fn start_upstream(upstream: &str, top: &str) -> Self {
        let top = format!("upstream = \"{upstream}\"\n{top}");
        Self::run(config(&socket_path(), &top), Inherited::default()).await
    }

    /// A gateway of `nodes`, each with its keys, once all are healthy. `placement` follows [`PLACEMENT`].
    pub async fn start_nodes(nodes: &[(&TestNode, &str)], top: &str, placement: &str) -> Self {
        let entries: String = nodes.iter().map(|(node, keys)| node.toml(keys)).collect();
        let top = format!("{top}\n{entries}{PLACEMENT}{placement}");
        let gw = Self::run(config(&socket_path(), &top), Inherited::default()).await;
        for (node, _) in nodes {
            gw.await_metric(&node_series("healthy", node.name), 1.0)
                .await;
        }
        gw
    }

    /// A gateway that takes its listeners from `inherited` where it can, as from systemd's socket activation.
    pub async fn run(config: Config, inherited: Inherited) -> Self {
        let server = Server::bind(config, inherited).await.unwrap();
        let addrs = server.local_addrs().unwrap();
        let [ListenAddr::Tcp(tcp), ListenAddr::Unix(unix)] = &addrs[..] else {
            panic!("the test configuration's two listeners: {addrs:?}")
        };
        let (tcp, unix) = (Target::Tcp(*tcp), Target::Unix(unix.clone()));
        let exposition = server.metrics();
        let (shutdown, stop) = oneshot::channel::<()>();
        let done = tokio::spawn(server.run(async move {
            let _ = stop.await;
            Stopped::Stop
        }));
        Self {
            tcp,
            unix,
            exposition,
            shutdown: Some(shutdown),
            done,
        }
    }

    /// Starts the shutdown; [`Gateway::stopped`] waits for the drain.
    pub fn shut_down(&mut self) {
        self.shutdown.take();
    }

    /// Shuts down, and gives the metrics once the gateway has drained, which it does in a moment.
    pub async fn stopped(mut self) -> String {
        self.shut_down();
        soon(&mut self.done).await.unwrap();
        self.exposition.encode()
    }

    /// The exposition, from the private socket, which asks for no key.
    pub async fn metrics(&self) -> String {
        get(&self.unix, "/metrics", &[]).await.text()
    }

    pub async fn await_metric(&self, series: &str, value: f64) {
        await_metric(&self.unix, series, value).await;
    }

    /// Asserts the value of each series, now.
    pub async fn assert_metrics(&self, expected: &[(&str, f64)]) {
        assert_metrics(&self.metrics().await, expected);
    }
}

/// Waits until the gateway that answers on `target`, a Unix socket, exports `series` at `value`: an outcome is counted
/// just after the client has seen the end of its response. A connection closed without an answer, as a predecessor
/// closes one it accepts while it stops, is tried again.
pub async fn await_metric(target: &Target, series: &str, value: f64) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let reply = try_call(target, request("GET", "/metrics", &[], "")).await;
        let current = reply.ok().and_then(|reply| metric(&reply.text(), series));
        if current == Some(value) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "{series} is {current:?}, not {value}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[track_caller]
pub fn assert_metrics(exposition: &str, expected: &[(&str, f64)]) {
    for (series, value) in expected {
        assert_eq!(metric(exposition, series), Some(*value), "{series}");
    }
}

/// The value of one series in an exposition.
pub fn metric(exposition: &str, series: &str) -> Option<f64> {
    let line = |line: &str| {
        Some(
            line.strip_prefix(series)?
                .strip_prefix(' ')?
                .parse()
                .unwrap(),
        )
    };
    exposition.lines().find_map(line)
}

pub fn outcome(class: &str, outcome: &str) -> String {
    format!("flatshare_gateway_request_outcomes_total{{class=\"{class}\",outcome=\"{outcome}\"}}")
}

pub fn in_flight(class: &str) -> String {
    format!("flatshare_gateway_in_flight{{class=\"{class}\"}}")
}

/// The requests of `class` that the admission point holds back.
pub fn waiting(class: &str) -> String {
    format!("flatshare_gateway_admission_waiting{{class=\"{class}\"}}")
}

pub fn upstream_errors(kind: &str) -> String {
    format!("flatshare_gateway_upstream_errors_total{{kind=\"{kind}\"}}")
}

/// `flatshare_gateway_node_<metric>` of `node`.
pub fn node_series(metric: &str, node: &str) -> String {
    format!("flatshare_gateway_node_{metric}{{node=\"{node}\"}}")
}

/// A response read in full.
#[derive(Debug)]
pub struct Reply {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Bytes,
}

impl Reply {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(|value| value.to_str().unwrap())
    }

    pub fn text(&self) -> String {
        String::from_utf8(self.body.to_vec()).unwrap()
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body).unwrap()
    }

    /// Asserts its status and its JSON error's code, and gives the error's message.
    #[track_caller]
    pub fn error(&self, status: u16, code: &str) -> String {
        assert_eq!(self.status, status, "{:?}", self.body);
        let error = &self.json()["error"];
        assert_eq!(error["code"], code, "{error}");
        error["message"].as_str().unwrap().to_owned()
    }

    /// The same for a refusal whose client is told to come back in a second.
    #[track_caller]
    pub fn refusal(&self, status: u16, code: &str) -> String {
        assert_eq!(self.header("retry-after"), Some("1"), "{:?}", self.body);
        self.error(status, code)
    }
}

pub fn request(
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> http::Request<Full<Bytes>> {
    let request = http::Request::builder()
        .method(method)
        .uri(path)
        .header("host", "gateway");
    headers
        .iter()
        .fold(request, |request, (name, value)| {
            request.header(*name, *value)
        })
        .body(Full::from(body.to_owned()))
        .unwrap()
}

/// What drives a client's connection. Dropping it closes the connection, as a client that goes away does.
pub struct Connection(JoinHandle<()>);

impl Drop for Connection {
    fn drop(&mut self) {
        self.0.abort();
    }
}

type Failed = Box<dyn Error + Send + Sync>;

/// A new connection, on which nothing is sent before its first request.
pub async fn connect(target: &Target) -> Result<(SendRequest<Full<Bytes>>, Connection), Failed> {
    Ok(match target {
        Target::Tcp(addr) => {
            let stream = TcpStream::connect(addr).await?;
            stream.set_nodelay(true)?;
            handshake(stream).await?
        }
        Target::Unix(path) => handshake(UnixStream::connect(path).await?).await?,
    })
}

/// Sends one request on a new connection, and gives the response's head once it comes.
async fn open(
    target: &Target,
    request: http::Request<Full<Bytes>>,
) -> Result<(Response<Incoming>, Connection), Failed> {
    let (mut sender, connection) = connect(target).await?;
    Ok((sender.send_request(request).await?, connection))
}

async fn handshake<I>(io: I) -> hyper::Result<(SendRequest<Full<Bytes>>, Connection)>
where
    I: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let (sender, connection) = http1::handshake(TokioIo::new(io)).await?;
    let driver = tokio::spawn(async move {
        let _ = connection.await;
    });
    Ok((sender, Connection(driver)))
}

/// Sends one request on a new connection and reads the whole response, if one comes.
pub async fn try_call(
    target: &Target,
    request: http::Request<Full<Bytes>>,
) -> Result<Reply, Failed> {
    let (response, _connection) = open(target, request).await?;
    let (parts, body) = response.into_parts();
    Ok(Reply {
        status: parts.status,
        headers: parts.headers,
        body: body.collect().await?.to_bytes(),
    })
}

pub async fn call(
    target: &Target,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> Reply {
    let reply = try_call(target, request(method, path, headers, body)).await;
    reply.unwrap()
}

pub async fn get(target: &Target, path: &str, headers: &[(&str, &str)]) -> Reply {
    call(target, "GET", path, headers, "").await
}

pub async fn post(target: &Target, path: &str, headers: &[(&str, &str)], body: &str) -> Reply {
    call(target, "POST", path, headers, body).await
}

pub async fn chat(target: &Target, headers: &[(&str, &str)]) -> Reply {
    post(target, COMPLETIONS, headers, CHAT).await
}

/// Sends a chat completion in the background. Aborting the task closes its connection.
pub fn spawn_chat(target: &Target, headers: &[(&str, &str)]) -> JoinHandle<Reply> {
    spawn_post(target, headers, CHAT)
}

pub fn spawn_post(target: &Target, headers: &[(&str, &str)], body: &str) -> JoinHandle<Reply> {
    let (target, request) = (target.clone(), request("POST", COMPLETIONS, headers, body));
    tokio::spawn(async move { try_call(&target, request).await.unwrap() })
}

/// Asserts that each request sent in the background was answered 200.
pub async fn all_ok(replies: impl IntoIterator<Item = JoinHandle<Reply>>) {
    for reply in replies {
        let reply = soon(reply).await.unwrap();
        assert_eq!(reply.status, 200, "{:?}", reply.body);
    }
}

/// Awaits what a gateway does in well under a second, so that a test whose gateway never does it fails.
pub async fn soon<T>(future: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(3), future)
        .await
        .expect("done within 3 s")
}

/// A chat completion's response as it streams. Dropping it closes the connection.
pub struct Stream {
    body: Incoming,
    /// What has come so far.
    pub bytes: Vec<u8>,
    broken: bool,
    _connection: Connection,
}

/// How a stream ended.
pub struct Ended {
    pub bytes: Vec<u8>,
    /// With an error, not cleanly.
    pub broken: bool,
    pub at: Instant,
}

impl Stream {
    /// Sends the chat completion, and gives its response from the headers on, a 200.
    pub async fn open(target: &Target, headers: &[(&str, &str)]) -> Self {
        let request = request("POST", COMPLETIONS, headers, CHAT);
        let (response, connection) = open(target, request).await.unwrap();
        assert_eq!(response.status(), 200);
        Self {
            body: response.into_body(),
            bytes: Vec::new(),
            broken: false,
            _connection: connection,
        }
    }

    /// The same, from its first frame on.
    pub async fn begin(target: &Target, headers: &[(&str, &str)]) -> Self {
        let mut stream = Self::open(target, headers).await;
        assert!(stream.next().await, "a first frame");
        stream
    }

    /// Reads the next frame; false once there is none.
    pub async fn next(&mut self) -> bool {
        match self.body.frame().await {
            Some(Ok(frame)) => self.bytes.extend_from_slice(&frame.into_data().unwrap()),
            Some(Err(_)) => {
                self.broken = true;
                return false;
            }
            None => return false,
        }
        true
    }

    /// Reads it to its end.
    pub async fn finish(mut self) -> Ended {
        while self.next().await {}
        Ended {
            bytes: self.bytes,
            broken: self.broken,
            at: Instant::now(),
        }
    }
}

impl Ended {
    /// Asserts that the stream relayed `relayed`, then one error event of `kind` and `code`, and then broke off, so
    /// that no client takes it for whole; gives the error's message.
    #[track_caller]
    pub fn cut(&self, relayed: &[u8], kind: &str, code: u16) -> String {
        let text = String::from_utf8_lossy(&self.bytes);
        assert!(
            self.broken,
            "a stream cut short must not end cleanly: {text}"
        );
        let event = self.bytes.strip_prefix(relayed);
        let event = event.unwrap_or_else(|| panic!("the upstream's bytes first: {text}"));
        let data = event
            .strip_prefix(b"data: ")
            .and_then(|data| data.strip_suffix(b"\n\n"))
            .unwrap_or_else(|| panic!("not one error event: {text}"));
        let event: serde_json::Value = serde_json::from_slice(data).unwrap();
        let message = event["error"]["message"].as_str().unwrap();
        let expected = serde_json::json!({"error": {"message": message, "type": kind, "param": null, "code": code}});
        assert_eq!(event, expected);
        message.to_owned()
    }
}

/// Sends a chat completion of the tenant `key` on a new connection to `tcp`: its head, with the headers `framing`, then
/// each of `parts` of its body as soon as there is one, for a client whose body comes slowly or never. Gives the answer,
/// read for up to five seconds, and how long after the head it was whole.
pub async fn slow_chat(
    tcp: &Target,
    key: &str,
    framing: &str,
    parts: impl Iterator<Item = Vec<u8>> + Send + 'static,
) -> (Reply, Duration) {
    let Target::Tcp(addr) = *tcp else {
        unreachable!("the TCP listener")
    };
    let head = format!(
        "POST {COMPLETIONS} HTTP/1.1\r\nHost: gateway\r\nAuthorization: Bearer {key}\r\n\
         Content-Type: application/json\r\n{framing}\r\n\r\n"
    );
    let client = move || {
        let mut stream = std::net::TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let sent = Instant::now();
        stream.write_all(head.as_bytes()).unwrap();
        for part in parts {
            // The gateway may have answered and closed already.
            if stream.write_all(&part).is_err() {
                break;
            }
        }
        let mut bytes = Vec::new();
        let mut buf = [0; 4096];
        loop {
            let read = stream.read(&mut buf).unwrap_or(0);
            bytes.extend_from_slice(&buf[..read]);
            match parsed(&bytes) {
                Some(reply) => return (reply, sent.elapsed()),
                None => assert!(read > 0, "no whole answer: {bytes:?}"),
            }
        }
    };
    tokio::task::spawn_blocking(client).await.unwrap()
}

/// The response `bytes` hold, once they hold the body its `Content-Length` gives.
fn parsed(bytes: &[u8]) -> Option<Reply> {
    let text = std::str::from_utf8(bytes).ok()?;
    let (head, body) = text.split_once("\r\n\r\n")?;
    let (status, headers) = head.split_once("\r\n")?;
    let headers: HeaderMap = headers
        .lines()
        .filter_map(|line| line.split_once(": "))
        .map(|(name, value)| (name.parse().unwrap(), value.parse().unwrap()))
        .collect();
    let reply = Reply {
        status: status.split(' ').nth(1)?.parse().ok()?,
        headers,
        body: Bytes::from(body.to_owned()),
    };
    let length: usize = reply.header("content-length")?.parse().ok()?;
    (body.len() >= length).then_some(reply)
}
