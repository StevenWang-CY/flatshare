//! The proxy tax: the latency `flatshare-gateway` adds over talking to the engine directly, and its CPU time.
//!
//! `cargo run --release -p flatshare-gateway --example overhead`
//!
//! A mock engine that answers at once, the client and two proxies run in this process, each on its own tokio
//! runtime with 4 worker threads, over loopback TCP with pooled keep-alive connections. Every scenario runs three
//! times: direct to the engine; through a bare reverse proxy on the same stack (axum server, hyper-util client,
//! bodies passed through untouched), which is the cost of the HTTP hop itself; and through `flatshare-gateway`.
//! "Added" is the gateway's quantile minus the direct one, as measured: negative where the gateway's came out
//! lower. The gateway formats its per-request log line, into a sink, as it does in production.
//! - Non-streaming: request sent to full response received, with a 2 KiB chat body and with a 64 KiB one.
//! - Streaming, first byte: request sent to the first SSE chunk received.
//! - Streaming, per chunk: the engine stamps each chunk as it writes it; the latency is stamp to receipt.
//!   Chunks are 1 ms apart, so they are not coalesced.
//! - CPU: busy time of the proxy's runtime workers per request (per stream for streaming rows), which includes
//!   the system calls the proxy makes.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::Request;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::serve::ListenerExt;
use bytes::Bytes;
use flatshare_gateway::{Config, Inherited, ListenAddr, Server};
use futures_util::stream;
use http::header::{AUTHORIZATION, CONTENT_TYPE, HOST};
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;
use sha2::{Digest, Sha256};
use tokio::net::TcpListener;
use tokio::runtime::{Handle, Runtime};

const KEY: &str = "overhead-key";
const METRICS_KEY: &str = "overhead-metrics-key";
const SESSION: &str = "0f3c2a9e-5b1d-4c8e-9a77-2d6f1e0b8c41";
const CHUNKS: usize = 8;
const CHUNK_GAP: Duration = Duration::from_millis(1);
const WORKERS: usize = 4;
const RESPONSE: &str = r#"{"id":"chatcmpl-1","object":"chat.completion","created":1792650000,"model":"qwen",
"choices":[{"index":0,"message":{"role":"assistant","content":"The table for four is booked for seven tonight. We will hold it for fifteen minutes."},"finish_reason":"stop"}],
"usage":{"prompt_tokens":512,"completion_tokens":21,"total_tokens":533,"prompt_tokens_details":{"cached_tokens":448}}}"#;

/// The clock of the engine's stamps and the client's receipts.
fn now_ns() -> u64 {
    static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);
    EPOCH.elapsed().as_nanos() as u64
}

/// Where requests go, and the runtime whose workers do the proxy's work (none when direct).
struct Target {
    addr: SocketAddr,
    runtime: Option<Handle>,
}

impl Target {
    fn busy(&self) -> Duration {
        self.runtime.as_ref().map_or(Duration::ZERO, |handle| {
            let metrics = handle.metrics();
            (0..metrics.num_workers())
                .map(|worker| metrics.worker_total_busy_duration(worker))
                .sum()
        })
    }
}

fn main() {
    tracing_subscriber::fmt()
        .json()
        .flatten_event(true)
        .with_writer(std::io::sink)
        .init();
    let (engine_rt, bare_rt, gateway_rt, client_rt) = (runtime(), runtime(), runtime(), runtime());
    let secrets =
        std::env::temp_dir().join(format!("flatshare-gw-overhead-{}", std::process::id()));
    std::fs::create_dir(&secrets).unwrap();
    let engine = engine_rt.block_on(start_engine());
    let targets = [
        Target {
            addr: engine,
            runtime: None,
        },
        Target {
            addr: bare_rt.block_on(start_bare_proxy(engine)),
            runtime: Some(bare_rt.handle().clone()),
        },
        Target {
            addr: gateway_rt.block_on(start_gateway(engine, &secrets)),
            runtime: Some(gateway_rt.handle().clone()),
        },
    ];
    client_rt.block_on(measure(&targets));
    let _ = std::fs::remove_dir_all(secrets);
}

fn runtime() -> Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(WORKERS)
        .enable_all()
        .build()
        .unwrap()
}

async fn serve(app: Router) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let listener = listener.tap_io(|tcp| tcp.set_nodelay(true).unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    addr
}

/// The mock engine: JSON at once, or `CHUNKS` stamped SSE chunks `CHUNK_GAP` apart (the first at once), and an
/// answering `/health`.
async fn start_engine() -> SocketAddr {
    let chat = |body: Bytes| async move {
        if memchr::memmem::find(&body, b"\"stream\":true").is_none() {
            return ([(CONTENT_TYPE, "application/json")], RESPONSE).into_response();
        }
        let chunks = stream::unfold(0, |i| async move {
            if i == CHUNKS {
                return None;
            }
            if i > 0 {
                tokio::time::sleep(CHUNK_GAP).await;
            }
            let chunk = format!(
                "data: {{\"t\":{},\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\
                 \"delta\":{{\"content\":\" token\"}},\"finish_reason\":null}}]}}\n\n",
                now_ns()
            );
            Some((Ok::<_, Infallible>(Bytes::from(chunk)), i + 1))
        });
        (
            [(CONTENT_TYPE, "text/event-stream")],
            Body::from_stream(chunks),
        )
            .into_response()
    };
    let app = Router::new()
        .route("/health", get(|| async {}))
        .route("/v1/chat/completions", post(chat));
    serve(app).await
}

fn client<B>() -> Client<HttpConnector, B>
where
    B: http_body::Body<Data: Send> + Send,
{
    let mut connector = HttpConnector::new();
    connector.set_nodelay(true);
    Client::builder(TokioExecutor::new()).build(connector)
}

/// A bare reverse proxy on the gateway's stack that forwards both bodies untouched: the HTTP hop alone.
async fn start_bare_proxy(engine: SocketAddr) -> SocketAddr {
    let client = client::<Body>();
    let forward = move |request: Request| {
        let client = client.clone();
        async move {
            let (mut parts, body) = request.into_parts();
            let uri = format!("http://{engine}{}", parts.uri.path());
            parts.uri = uri.parse().unwrap();
            let response = client.request(http::Request::from_parts(parts, body)).await;
            response.unwrap().map(Body::new)
        }
    };
    serve(Router::new().fallback(forward)).await
}

/// A gateway in front of `engine`, without the canary, whose requests the engine would answer among the measured ones.
async fn start_gateway(engine: SocketAddr, secrets: &Path) -> SocketAddr {
    let digest = Sha256::digest(KEY);
    let digest: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    let config = format!(
        r#"upstream = "http://{engine}"
           cache_salt_secret_file = "{}"
           metrics_key_file = "{}"
           [[listen]]
           tcp = "127.0.0.1:0"
           [tenants.agents]
           keys_sha256 = ["{digest}"]
           trusted = true
           default_class = "interactive"
           [canary]
           enabled = false"#,
        secret_file(secrets, "cache-salt-secret", &"ab".repeat(32)).display(),
        secret_file(secrets, "metrics-key", METRICS_KEY).display(),
    );
    let config = Config::from_toml(&config).unwrap();
    let server = Server::bind(config, Inherited::default()).await.unwrap();
    let addrs = server.local_addrs().unwrap();
    let [ListenAddr::Tcp(addr)] = addrs[..] else {
        unreachable!("the configuration has one TCP listener")
    };
    tokio::spawn(server.run(std::future::pending()));
    addr
}

/// A secret's file, mode 600.
fn secret_file(directory: &Path, name: &str, secret: &str) -> PathBuf {
    let path = directory.join(name);
    std::fs::write(&path, format!("{secret}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    path
}

/// Sorted latency samples of one run, in nanoseconds, and the proxy's busy time.
#[derive(Default)]
struct Samples {
    requests: Vec<u64>,
    first_bytes: Vec<u64>,
    chunks: Vec<u64>,
    busy: Duration,
}

type HttpClient = Client<HttpConnector, Full<Bytes>>;

async fn measure(targets: &[Target; 3]) {
    let client = client();
    let small = chat_body(2 << 10, false);
    let large = chat_body(64 << 10, false);
    let streaming = chat_body(2 << 10, true);
    // Warm every path: connections, allocator, metric series.
    for target in targets {
        run(&client, target, &small, 64, 2_000).await;
        run(&client, target, &streaming, 16, 200).await;
    }

    println!(
        "flatshare-gateway proxy tax: {} {}, {WORKERS} worker threads per runtime. Microseconds; p50 / p99.\n",
        std::env::consts::OS,
        std::env::consts::ARCH,
    );
    println!(
        "| Scenario | Concurrency | Samples | Direct | Bare proxy | flatshare-gateway | Added by flatshare-gateway | CPU per request, bare / flatshare-gateway |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    let scenarios: [(&str, &Bytes, &[usize], usize); 3] = [
        ("Non-streaming, 2 KiB body", &small, &[1, 8, 64], 5_000),
        ("Non-streaming, 64 KiB body", &large, &[1, 8], 1_000),
        ("Streaming", &streaming, &[1, 8, 64], 500),
    ];
    for (name, body, concurrencies, per_task) in scenarios {
        for &concurrency in concurrencies {
            let count = per_task * concurrency.min(8);
            let mut runs = Vec::with_capacity(3);
            for target in targets {
                runs.push(run(&client, target, body, concurrency, count).await);
            }
            if name == "Streaming" {
                let first_byte = format!("{name}, first byte");
                row(&first_byte, concurrency, &runs, |s| &s.first_bytes, count);
                let per_chunk = format!("{name}, per chunk");
                row(&per_chunk, concurrency, &runs, |s| &s.chunks, count);
            } else {
                row(name, concurrency, &runs, |s| &s.requests, count);
            }
        }
    }
    println!();
    report_gateway_metric(&client, targets[2].addr).await;
}

fn row(
    scenario: &str,
    concurrency: usize,
    runs: &[Samples],
    samples: fn(&Samples) -> &Vec<u64>,
    count: usize,
) {
    let quantiles = |run: &Samples| {
        let sorted = samples(run);
        [0.5, 0.99].map(|q| sorted[((sorted.len() - 1) as f64 * q).round() as usize] as f64 / 1e3)
    };
    let cpu = |run: &Samples| run.busy.as_secs_f64() * 1e6 / count as f64;
    let pair = |[p50, p99]: [f64; 2]| {
        // Adding zero turns a negative zero into zero.
        format!("{:.0} / {:.0}", p50.round() + 0.0, p99.round() + 0.0)
    };
    let [direct, bare, gateway] = [0, 1, 2].map(|run| quantiles(&runs[run]));
    println!(
        "| {scenario} | {concurrency} | {} | {} | {} | {} | {} | {} |",
        samples(&runs[2]).len(),
        pair(direct),
        pair(bare),
        pair(gateway),
        pair([gateway[0] - direct[0], gateway[1] - direct[1]]),
        pair([cpu(&runs[1]), cpu(&runs[2])]),
    );
}

/// Runs `total` requests from `concurrency` tasks, which start staggered over one stream's length, so that streams do
/// not run in lockstep.
async fn run(
    client: &HttpClient,
    target: &Target,
    body: &Bytes,
    concurrency: usize,
    total: usize,
) -> Samples {
    let busy_before = target.busy();
    let tasks: Vec<_> = (0..concurrency)
        .map(|task| {
            let (client, body, addr) = (client.clone(), body.clone(), target.addr);
            let count = total / concurrency + usize::from(task < total % concurrency);
            let stagger = CHUNK_GAP * (CHUNKS * task / concurrency) as u32;
            tokio::spawn(async move {
                tokio::time::sleep(stagger).await;
                let mut samples = Samples::default();
                for _ in 0..count {
                    one(&client, addr, body.clone(), &mut samples).await;
                }
                samples
            })
        })
        .collect();
    let mut all = Samples::default();
    for task in tasks {
        let samples = task.await.unwrap();
        all.requests.extend(samples.requests);
        all.first_bytes.extend(samples.first_bytes);
        all.chunks.extend(samples.chunks);
    }
    all.busy = target.busy() - busy_before;
    for samples in [&mut all.requests, &mut all.first_bytes, &mut all.chunks] {
        samples.sort_unstable();
    }
    all
}

/// Sends one request and records when its response's first byte, each later chunk and its end came.
async fn one(client: &HttpClient, addr: SocketAddr, body: Bytes, samples: &mut Samples) {
    let request = http::Request::post(format!("http://{addr}/v1/chat/completions"))
        .header(HOST, "gateway")
        .header(AUTHORIZATION, format!("Bearer {KEY}"))
        .header(CONTENT_TYPE, "application/json")
        .header("x-session-id", SESSION)
        .body(Full::new(body))
        .unwrap();
    let started = Instant::now();
    let response = client.request(request).await.unwrap();
    assert!(response.status().is_success(), "{}", response.status());
    let mut body = response.into_body();
    let mut chunks = 0;
    let mut first_byte = None;
    while let Some(frame) = body.frame().await {
        let received = now_ns();
        first_byte.get_or_insert_with(|| started.elapsed());
        for stamp in stamps(&frame.unwrap().into_data().unwrap()) {
            // The first chunk is the first byte; the later ones measure the per-chunk path.
            if chunks > 0 {
                samples.chunks.push(received.saturating_sub(stamp));
            }
            chunks += 1;
        }
    }
    samples.requests.push(started.elapsed().as_nanos() as u64);
    samples
        .first_bytes
        .push(first_byte.unwrap().as_nanos() as u64);
    assert!(chunks == 0 || chunks == CHUNKS, "{chunks} chunks");
}

/// The engine's write stamps in an SSE frame, which may hold more than one event.
fn stamps(data: &[u8]) -> impl Iterator<Item = u64> + '_ {
    memchr::memmem::find_iter(data, b"\"t\":").map(move |at| {
        data[at + 4..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .fold(0, |n, b| n * 10 + u64::from(b - b'0'))
    })
}

/// A chat request of about `size` bytes, with a session key as Codex sends it.
fn chat_body(size: usize, stream: bool) -> Bytes {
    let text = "Please check the reservation book for Friday evening and tell me what is free. "
        .repeat(size / 80);
    let body = serde_json::json!({
        "model": "qwen",
        "messages": [{"role": "system", "content": "You are a helpful assistant."},
                     {"role": "user", "content": text}],
        "max_tokens": 64,
        "stream": stream,
        "prompt_cache_key": SESSION,
    });
    Bytes::from(body.to_string())
}

/// The gateway's own view of its overhead, from `flatshare_gateway_overhead_seconds`.
async fn report_gateway_metric(client: &HttpClient, gateway: SocketAddr) {
    let request = http::Request::get(format!("http://{gateway}/metrics"))
        .header(HOST, "gateway")
        .header(AUTHORIZATION, format!("Bearer {METRICS_KEY}"))
        .body(Full::default())
        .unwrap();
    let response = client.request(request).await.unwrap();
    let text = String::from_utf8(response.collect().await.unwrap().to_bytes().to_vec()).unwrap();
    let route = "route=\"/v1/chat/completions\"";
    let series = |suffix: String| -> f64 {
        let name = format!("flatshare_gateway_overhead_seconds_{suffix}");
        text.lines()
            .find_map(|line| line.strip_prefix(&name)?.trim().parse().ok())
            .unwrap()
    };
    let count = series(format!("count{{{route}}}"));
    let mean = series(format!("sum{{{route}}}")) / count;
    let within = |le: &str| series(format!("bucket{{le=\"{le}\",{route}}}")) / count * 100.0;
    println!(
        "flatshare_gateway_overhead_seconds, all {count:.0} requests: mean {:.0} us; {:.1}% within 100 us, \
         {:.1}% within 500 us, {:.2}% within 2 ms",
        mean * 1e6,
        within("0.0001"),
        within("0.0005"),
        within("0.002"),
    );
}
