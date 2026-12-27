//! The gateway configuration: one TOML file, validated in full before anything binds. The crate README lists every
//! key; `deploy/cyan/gateway.example.toml` is a complete file. This is what a valid file configures; [`file`] is the
//! file as written, and its rules.

mod file;
#[cfg(test)]
mod tests;

use std::fmt;
use std::net::SocketAddr;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::time::Duration;

use flatshare_proto::SloClass;
use http::uri::Authority;
use serde::{Deserialize, Serialize};

pub(crate) use self::file::Seconds;
use self::file::seconds;
pub use crate::harness::config::AdmissionConfig;

/// A validated configuration.
#[derive(Clone, Debug)]
pub struct Config {
    pub upstreams: Upstreams,
    pub engine: EngineConfig,
    /// The admission point; `None` (policy "none") sends every request upstream at once.
    pub admission: Option<AdmissionConfig>,
    pub listeners: Vec<Listen>,
    pub tenants: Vec<TenantConfig>,
    /// The key of every tenant's `cache_salt`, from `cache_salt_secret_file`.
    pub cache_salt_secret: CacheSaltSecret,
    /// What `GET /metrics` asks of a request on a TCP listener, from `metrics_key_file`; `None` only without a TCP
    /// listener.
    pub metrics_key: Option<MetricsKey>,
    /// The largest request body accepted.
    pub max_body_bytes: usize,
    /// What each class's requests may ask for, strictest first ([`Config::class`]).
    pub classes: [ClassConfig; 3],
    /// The choices a request may ask for at most.
    pub max_choices: u32,
    /// The inference requests in flight at most, from their headers to their end.
    pub max_in_flight: usize,
    /// The requests waiting at the admission point at most, in all its queues.
    pub max_queued: usize,
    /// The bytes of request bodies held at most, in all.
    pub max_buffered_body_bytes: usize,
    /// The frames buffered between the upstream and a client before backpressure reaches the upstream.
    pub stream_buffer_frames: usize,
    /// How long that buffer may stay full before the stream is aborted as stalled.
    pub stall_timeout: Duration,
    /// How long a shutdown waits for in-flight requests, and how far into it background requests are cut, so that the
    /// longest agent turn does not hold up a stop or a reload.
    pub drain_timeout: Duration,
    pub background_drain: Duration,
    /// Lifecycle-event ids remembered for deduplication, and for how long.
    pub event_dedup_capacity: usize,
    pub event_dedup_ttl: Duration,
    pub log_format: LogFormat,
    pub log_level: LogLevel,
}

impl Config {
    /// The configuration of `class`'s requests.
    pub fn class(&self, class: SloClass) -> &ClassConfig {
        &self.classes[class as usize]
    }
}

/// Why a configuration was refused.
#[derive(Debug)]
pub struct ConfigError(String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

/// What the gateway sends its requests to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Upstreams {
    /// One engine, spoken to over plain HTTP/1.1 (`upstream`).
    One(UpstreamAddr),
    /// GPU nodes, each with its engine, in the file's order (`[[nodes]]`), and how sessions are placed on them.
    Nodes(Vec<NodeConfig>, Placement),
}

/// Where an engine or a speech server listens: `http://host:port`, or `unix:` and the path of its socket.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "String")]
pub enum UpstreamAddr {
    Tcp(Authority),
    Unix(PathBuf),
}

impl fmt::Display for UpstreamAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tcp(authority) => write!(f, "http://{authority}"),
            Self::Unix(path) => write!(f, "unix:{}", path.display()),
        }
    }
}

/// How the gateway speaks to its engines.
#[derive(Clone, Copy, Debug)]
pub struct EngineConfig {
    /// How long an idle connection is kept for reuse. It must be shorter than the engine's own keep-alive, or a request
    /// can be sent on a connection the engine is closing.
    pub idle_timeout: Duration,
    pub priority: PrioritySignals,
    /// The inference canary; `None` when `[canary] enabled = false`.
    pub canary: Option<Canary>,
}

/// `upstream_priority`: where the class's priority goes in each upstream request. Engines and routers read it in
/// different places, and a stock deployment sends none, so each is a choice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrioritySignals {
    /// `X-Vllm-Priority`, the class's engine priority (realtime 0, interactive 1, background 2), which vLLM's priority
    /// scheduling reads.
    pub vllm_header: bool,
    /// The same number as the body's `priority`, which SGLang's priority scheduling reads.
    pub body: bool,
    /// `X-SMG-Priority`: `system`, `interactive` or `bulk`, which SMG's priority scheduler reads.
    pub smg_header: bool,
}

/// `[canary]`: a one-token generation, sent only when no inference succeeded within `interval` ([`crate::canary`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Canary {
    pub interval: Duration,
    pub timeout: Duration,
    /// The failures in a row, with nothing succeeding between them, that make the engine degraded.
    pub degraded_after: u32,
}

/// One `[[nodes]]` entry: a GPU node, its engine and its speech servers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeConfig {
    /// Its name, in `/nodes`, the metrics' `node` label and `POST /v1/sessions`' answers.
    pub name: String,
    /// Its engine.
    pub upstream: UpstreamAddr,
    /// Whether it takes realtime sessions (calls), and interactive and background ones (agents).
    pub realtime: bool,
    pub background: bool,
    /// The realtime sessions placed on it at most.
    pub max_calls: usize,
    /// The agents' sessions placed on it at most; `None` for no bound.
    pub max_agents: Option<usize>,
    /// Its speech servers, whose `/health` its health needs, and which a call placed on it binds to.
    pub stt: Option<UpstreamAddr>,
    pub tts: Option<UpstreamAddr>,
    /// Whether it drains: it takes no new session, keeps its calls until they end, and its agents' sessions move by
    /// their next request, so that it empties for maintenance without an error.
    pub draining: bool,
}

/// `[placement]`: how sessions are placed on the nodes, and when a node is healthy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Placement {
    /// How long a session keeps its node without a request.
    #[serde(rename = "idle_s", deserialize_with = "seconds")]
    pub idle: Duration,
    /// How often each node is checked, and how long a speech server's `/health` may take.
    #[serde(rename = "health_interval_s", deserialize_with = "seconds")]
    pub health_interval: Duration,
    #[serde(rename = "health_timeout_s", deserialize_with = "seconds")]
    pub health_timeout: Duration,
    /// The failed checks in a row that make a healthy node unhealthy, and the passed ones that make it healthy again.
    pub unhealthy_after: NonZeroU32,
    pub healthy_after: NonZeroU32,
    /// The interactive and background requests in flight at most on a node that covers for another.
    pub failover_background_max_in_flight: usize,
    pub calls: CallPlacement,
}

impl Default for Placement {
    fn default() -> Self {
        Self {
            // As long as a session's prefix cache is worth keeping. A call's session ends with the call.
            idle: Duration::from_secs(300),
            health_interval: Duration::from_secs(1),
            health_timeout: Duration::from_secs(1),
            unhealthy_after: const { NonZeroU32::new(3).unwrap() },
            healthy_after: const { NonZeroU32::new(2).unwrap() },
            failover_background_max_in_flight: 0,
            calls: CallPlacement::Spread,
        }
    }
}

/// `calls`: which of the available realtime nodes with a free call slot a call goes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CallPlacement {
    /// The one with the fewest calls, then the fewest requests in flight.
    Spread,
    /// The first in the file's order: a later node is a warm spare, which takes calls only while the earlier ones are
    /// full or not available.
    Fill,
}

/// `[classes.<class>]`: what the requests of one class may ask for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassConfig {
    /// The cap on a reply, in tokens ([`crate::bounds`]); `None` caps none.
    pub max_reply_tokens: Option<u32>,
    /// The class's requests in flight at most.
    pub max_in_flight: usize,
    /// The deadlines ([`crate::deadline`]) of the body's upload, of a wait at the admission point, of an attempt's
    /// response headers, of the first content and the whole request from the receipt, and of the wait between two
    /// frames.
    pub upload_timeout: Duration,
    pub queue_timeout: Duration,
    pub headers_timeout: Duration,
    pub first_content_timeout: Duration,
    pub idle_timeout: Duration,
    pub total_timeout: Duration,
    /// The service level's objective for the first content, from the receipt; `None`: completing is enough.
    pub first_content_objective: Option<Duration>,
}

impl ClassConfig {
    /// A class's defaults. The classes' bounds leave each other room under `max_in_flight`'s default of 1,024:
    /// interactive and background requests together reach 768 at most, so a flood of them cannot take the realtime
    /// class's 128. The deadlines are a few times what the evaluation's requests took at most.
    pub(crate) fn defaults(class: SloClass) -> Self {
        let s = Duration::from_secs;
        let (max_in_flight, first_content, idle, total) = match class {
            SloClass::Realtime => (128, 60, 30, 300),
            SloClass::Interactive => (256, 600, 600, 1800),
            SloClass::Background => (512, 600, 600, 3600),
        };
        // docs/PRODUCTION.md's objective: 95% of the realtime requests have their first content within 250 ms.
        let objective = (class == SloClass::Realtime).then_some(Duration::from_millis(250));
        Self {
            max_reply_tokens: None,
            max_in_flight,
            upload_timeout: s(60),
            queue_timeout: s(120),
            headers_timeout: s(600),
            first_content_timeout: s(first_content),
            idle_timeout: s(idle),
            total_timeout: s(total),
            first_content_objective: objective,
        }
    }
}

/// One listener.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Listen {
    pub addr: ListenAddr,
    /// The tenant that requests without a known API key belong to. Only Unix sockets may name one: their file mode
    /// keeps other users out, while any local user can reach a loopback TCP port.
    pub tenant: Option<String>,
}

/// Where a listener binds: a loopback TCP address or a Unix socket path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ListenAddr {
    Tcp(SocketAddr),
    Unix(PathBuf),
}

/// A tenant: who a request belongs to, what it may ask for, and its cache namespace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TenantConfig {
    pub name: String,
    /// SHA-256 digests of the tenant's API keys. The keys themselves never appear in the configuration.
    pub keys_sha256: Vec<[u8; 32]>,
    /// A trusted tenant may name its sessions, choose its class and post lifecycle events.
    pub trusted: bool,
    /// May choose a class per inference request without gaining session or event authority.
    pub allow_class_header: bool,
    pub default_class: SloClass,
    /// The strictest class the tenant may use; a stricter request is clamped to it.
    pub max_class: SloClass,
    /// The tenant's requests in flight at most.
    pub max_in_flight: usize,
}

/// The secret the tenants' cache salts are derived from, which its `Debug` does not show.
#[derive(Clone, PartialEq, Eq)]
pub struct CacheSaltSecret(pub(crate) [u8; 32]);

impl fmt::Debug for CacheSaltSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CacheSaltSecret(..)")
    }
}

/// The SHA-256 of the metrics key, which its `Debug` does not show.
#[derive(Clone, PartialEq, Eq)]
pub struct MetricsKey(pub(crate) [u8; 32]);

impl fmt::Debug for MetricsKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MetricsKey(..)")
    }
}

/// `log_format`: human-readable lines, or one JSON object per line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogFormat {
    Text,
    Json,
}

/// `log_level`: the most verbose level logged.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogLevel {
    Error,
    Warn,
    Info,
    Debug,
    Trace,
}
