//! The configuration file as written, and the rules that make it a [`Config`].

use std::collections::{BTreeMap, HashSet};
use std::net::SocketAddr;
use std::num::{NonZeroU32, NonZeroUsize};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use flatshare_proto::SloClass;
use http::uri::{Scheme, Uri};
use serde::{Deserialize, Deserializer, de::Error as _};
use sha2::{Digest, Sha256};

use super::{
    CacheSaltSecret, Canary, ClassConfig, Config, ConfigError, EngineConfig, Listen, ListenAddr,
    LogFormat, LogLevel, MetricsKey, NodeConfig, Placement, PrioritySignals, TenantConfig,
    UpstreamAddr, Upstreams,
};
use crate::harness;

impl Config {
    /// Reads and validates a configuration file.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let fail = |cause: String| ConfigError(format!("{}: {cause}", path.display()));
        let text = std::fs::read_to_string(path).map_err(|err| fail(err.to_string()))?;
        parse(&text).map_err(fail)
    }

    /// Parses and validates a configuration from TOML text.
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        parse(text).map_err(ConfigError)
    }
}

fn parse(text: &str) -> Result<Config, String> {
    toml::from_str::<File>(text)
        .map_err(|err| err.to_string())?
        .validate()
}

/// The file; a missing key takes its value from [`File::default`].
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct File {
    upstream: String,
    nodes: Vec<RawNode>,
    placement: Option<Placement>,
    upstream_idle_timeout_s: Seconds,
    upstream_priority: Vec<PrioritySignal>,
    admission: toml::Table,
    listen: Vec<RawListen>,
    tenants: BTreeMap<String, RawTenant>,
    cache_salt_secret_file: Option<PathBuf>,
    metrics_key_file: Option<PathBuf>,
    max_body_bytes: usize,
    classes: RawClasses,
    canary: RawCanary,
    max_choices: u32,
    max_in_flight: usize,
    max_queued: usize,
    max_buffered_body_bytes: usize,
    stream_buffer_frames: usize,
    stall_timeout_s: Seconds,
    /// Every class's default.
    headers_timeout_s: Seconds,
    drain_timeout_s: Seconds,
    /// 0 cuts at once.
    background_drain_s: f64,
    event_dedup_capacity: usize,
    event_dedup_ttl_s: Seconds,
    log_format: LogFormat,
    log_level: LogLevel,
}

impl Default for File {
    fn default() -> Self {
        let s = |seconds| Seconds(Duration::from_secs(seconds));
        Self {
            upstream: String::new(),
            nodes: Vec::new(),
            placement: None,
            // vLLM closes idle connections after VLLM_HTTP_TIMEOUT_KEEP_ALIVE, 5 s by default.
            upstream_idle_timeout_s: s(4),
            upstream_priority: vec![PrioritySignal::VllmHeader],
            admission: toml::Table::new(),
            listen: Vec::new(),
            tenants: BTreeMap::new(),
            cache_salt_secret_file: None,
            metrics_key_file: None,
            max_body_bytes: 32 << 20,
            classes: RawClasses::default(),
            canary: RawCanary::default(),
            max_choices: 1,
            // Envoy's circuit breakers' default for requests in flight.
            max_in_flight: 1024,
            max_queued: 256,
            // Eight bodies of the largest size; a coding agent's request is about 130 KB.
            max_buffered_body_bytes: 256 << 20,
            stream_buffer_frames: 64,
            stall_timeout_s: s(30),
            headers_timeout_s: s(600),
            drain_timeout_s: s(30),
            background_drain_s: 5.0,
            event_dedup_capacity: 100_000,
            event_dedup_ttl_s: s(600),
            log_format: LogFormat::Text,
            log_level: LogLevel::Info,
        }
    }
}

impl File {
    fn validate(self) -> Result<Config, String> {
        for (key, zero) in [
            ("max_body_bytes", self.max_body_bytes == 0),
            ("max_choices", self.max_choices == 0),
            ("max_in_flight", self.max_in_flight == 0),
            ("max_queued", self.max_queued == 0),
            ("stream_buffer_frames", self.stream_buffer_frames == 0),
            ("event_dedup_capacity", self.event_dedup_capacity == 0),
        ] {
            if zero {
                return Err(format!("{key} must be positive"));
            }
        }
        if self.max_buffered_body_bytes < self.max_body_bytes {
            return Err(format!(
                "max_buffered_body_bytes ({}) must be at least max_body_bytes ({}), or no body of that size could be \
                 read",
                self.max_buffered_body_bytes, self.max_body_bytes
            ));
        }
        let Seconds(drain_timeout) = self.drain_timeout_s;
        let background_drain = Duration::try_from_secs_f64(self.background_drain_s)
            .ok()
            .filter(|grace| *grace <= drain_timeout)
            .ok_or_else(|| {
                format!(
                    "background_drain_s must be a number of seconds from 0 to drain_timeout_s ({})",
                    drain_timeout.as_secs_f64()
                )
            })?;
        let upstreams = upstreams(&self.upstream, self.nodes, self.placement)?;
        let admission = harness::config::validate(self.admission)?;
        if admission.is_some() && matches!(upstreams, Upstreams::Nodes(..)) {
            return Err(
                "an [admission] policy is for one upstream: with [[nodes]] each engine would need an admission point \
                 of its own"
                    .into(),
            );
        }
        let tenants = tenants(self.tenants)?;
        let listeners = listeners(self.listen, &tenants)?;
        let tcp = |listen: &Listen| matches!(listen.addr, ListenAddr::Tcp(_));
        let tcp = listeners.iter().any(tcp);
        Ok(Config {
            upstreams,
            engine: EngineConfig {
                idle_timeout: self.upstream_idle_timeout_s.0,
                priority: priority_signals(&self.upstream_priority)?,
                canary: self.canary.validate()?,
            },
            admission,
            listeners,
            tenants,
            cache_salt_secret: cache_salt_secret(self.cache_salt_secret_file)?,
            metrics_key: metrics_key(self.metrics_key_file, tcp)?,
            max_body_bytes: self.max_body_bytes,
            classes: self.classes.validate(self.headers_timeout_s.0),
            max_choices: self.max_choices,
            max_in_flight: self.max_in_flight,
            max_queued: self.max_queued,
            max_buffered_body_bytes: self.max_buffered_body_bytes,
            stream_buffer_frames: self.stream_buffer_frames,
            stall_timeout: self.stall_timeout_s.0,
            drain_timeout,
            background_drain,
            event_dedup_capacity: self.event_dedup_capacity,
            event_dedup_ttl: self.event_dedup_ttl_s.0,
            log_format: self.log_format,
            log_level: self.log_level,
        })
    }
}

/// A duration as the file writes it.
#[derive(Clone, Copy, Deserialize)]
pub(crate) struct Seconds(#[serde(deserialize_with = "seconds")] pub Duration);

pub(super) fn seconds<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Duration, D::Error> {
    positive(f64::deserialize(deserializer)?).map_err(D::Error::custom)
}

/// A positive number of seconds, at most about 32 years: a clock overflows, and panics, past about 9.2e18 s from now,
/// so every deadline and expiry stays far inside it.
fn positive(seconds: f64) -> Result<Duration, String> {
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|duration| !duration.is_zero() && seconds <= 1e9)
        .ok_or_else(|| format!("{seconds:?} is not a positive number of seconds, at most 1e9"))
}

/// The engine, or the nodes: one of the two.
fn upstreams(
    upstream: &str,
    nodes: Vec<RawNode>,
    placement: Option<Placement>,
) -> Result<Upstreams, String> {
    if nodes.is_empty() {
        if placement.is_some() {
            return Err("[placement] needs [[nodes]]".into());
        }
        let upstream = UpstreamAddr::try_from(upstream.to_owned());
        return Ok(Upstreams::One(
            upstream.map_err(|err| format!("upstream: {err}"))?,
        ));
    }
    if !upstream.is_empty() {
        return Err("set upstream or [[nodes]], not both: each node names its own engine".into());
    }
    let nodes = nodes
        .into_iter()
        .map(RawNode::validate)
        .collect::<Result<Vec<_>, _>>()?;
    for (i, node) in nodes.iter().enumerate() {
        for other in &nodes[..i] {
            if other.name == node.name {
                return Err(format!("nodes: {:?} is named twice", node.name));
            }
            if other.upstream == node.upstream {
                return Err(format!(
                    "nodes.{}.upstream is nodes.{}'s: one engine would count as two nodes",
                    node.name, other.name
                ));
            }
        }
    }
    for (role, taken) in [
        ("realtime", nodes.iter().any(|node| node.realtime)),
        ("background", nodes.iter().any(|node| node.background)),
    ] {
        if !taken {
            return Err(format!(
                "no node has the {role} role, so no {role} session could be placed"
            ));
        }
    }
    Ok(Upstreams::Nodes(nodes, placement.unwrap_or_default()))
}

impl TryFrom<String> for UpstreamAddr {
    type Error = String;

    fn try_from(raw: String) -> Result<Self, String> {
        let unexpected = || {
            format!(
                "{raw:?}: expected http://host:port with no path, or unix: and an absolute socket path"
            )
        };
        if let Some(path) = raw.strip_prefix("unix:") {
            let path = Path::new(path);
            // One spelling: `unix://host/...` reads as a URL with an authority, which a socket has not.
            if !path.is_absolute() || path.as_os_str().as_encoded_bytes().starts_with(b"//") {
                return Err(unexpected());
            }
            // A path longer than a socket address holds would fail every connection.
            if std::os::unix::net::SocketAddr::from_pathname(path).is_err() {
                return Err(format!(
                    "{raw:?}: the path is too long for a Unix socket address"
                ));
            }
            return Ok(Self::Unix(path.to_owned()));
        }
        let uri: Uri = raw
            .parse()
            .map_err(|err| format!("{}: {err}", unexpected()))?;
        let root = matches!(uri.path(), "" | "/") && uri.query().is_none();
        match (uri.scheme(), uri.authority()) {
            (Some(scheme), Some(authority)) if *scheme == Scheme::HTTP && root => {
                Ok(Self::Tcp(authority.clone()))
            }
            _ => Err(unexpected()),
        }
    }
}

/// A role a node takes: the classes whose sessions it is given.
#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Role {
    /// Realtime sessions: calls.
    Realtime,
    /// Interactive and background sessions: agents.
    Background,
}

/// A `[[nodes]]` entry.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawNode {
    name: String,
    upstream: UpstreamAddr,
    #[serde(default = "RawNode::every_role")]
    roles: Vec<Role>,
    #[serde(default = "RawNode::two_calls")]
    max_calls: usize,
    max_agents: Option<RawMaxAgents>,
    stt: Option<UpstreamAddr>,
    tts: Option<UpstreamAddr>,
    #[serde(default)]
    draining: bool,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(
    untagged,
    expecting = "expected a positive count of agents' sessions, or \"unbounded\""
)]
enum RawMaxAgents {
    Count(NonZeroUsize),
    Word(Unbounded),
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Unbounded {
    Unbounded,
}

impl RawNode {
    fn every_role() -> Vec<Role> {
        vec![Role::Realtime, Role::Background]
    }

    /// As many as the evaluation measured on one card.
    fn two_calls() -> usize {
        2
    }

    fn validate(self) -> Result<NodeConfig, String> {
        let name = valid_name("nodes", self.name)?;
        let fail = |cause: &str| Err(format!("nodes.{name}.{cause}"));
        let realtime = self.roles.contains(&Role::Realtime);
        let background = self.roles.contains(&Role::Background);
        if self.roles.is_empty()
            || self.roles.len() != usize::from(realtime) + usize::from(background)
        {
            return fail("roles must name realtime, background or both, each once");
        }
        if realtime && self.max_calls == 0 {
            return fail("max_calls must be positive for a node with the realtime role");
        }
        // Agents that run unbounded beside a node's calls make their replies late, so a node with both roles names a
        // bound, or says that it has none.
        let max_agents = match self.max_agents {
            Some(_) if !background => {
                return fail(
                    "max_agents is for a node with the background role: this one takes no agents' sessions",
                );
            }
            None if realtime && background => {
                return fail(
                    "max_agents must be set for a node with both roles: the agents' sessions it runs beside its \
                     calls, or \"unbounded\"",
                );
            }
            Some(RawMaxAgents::Count(count)) => Some(count.get()),
            Some(RawMaxAgents::Word(Unbounded::Unbounded)) | None => None,
        };
        Ok(NodeConfig {
            name,
            upstream: self.upstream,
            realtime,
            background,
            max_calls: self.max_calls,
            max_agents,
            stt: self.stt,
            tts: self.tts,
            draining: self.draining,
        })
    }
}

/// One entry of `upstream_priority`.
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum PrioritySignal {
    VllmHeader,
    Body,
    SmgHeader,
}

fn priority_signals(listed: &[PrioritySignal]) -> Result<PrioritySignals, String> {
    let mut signals = PrioritySignals::default();
    for signal in listed {
        let set = match signal {
            PrioritySignal::VllmHeader => &mut signals.vllm_header,
            PrioritySignal::Body => &mut signals.body,
            PrioritySignal::SmgHeader => &mut signals.smg_header,
        };
        if std::mem::replace(set, true) {
            return Err("upstream_priority lists a signal twice".into());
        }
    }
    Ok(signals)
}

/// `[canary]`.
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawCanary {
    enabled: bool,
    interval_s: f64,
    timeout_s: f64,
    degraded_after: u32,
}

impl Default for RawCanary {
    fn default() -> Self {
        Self {
            enabled: true,
            interval_s: 30.0,
            // A canary waits at the lowest priority behind every class's prefill.
            timeout_s: 60.0,
            degraded_after: 3,
        }
    }
}

impl RawCanary {
    fn validate(self) -> Result<Option<Canary>, String> {
        // Its other keys may hold anything while it is off: the evaluation's runs switch it off over a deployment's
        // table.
        if !self.enabled {
            return Ok(None);
        }
        if self.degraded_after == 0 {
            return Err("canary.degraded_after must be positive".into());
        }
        Ok(Some(Canary {
            interval: positive(self.interval_s).map_err(|e| format!("canary.interval_s: {e}"))?,
            timeout: positive(self.timeout_s).map_err(|e| format!("canary.timeout_s: {e}"))?,
            degraded_after: self.degraded_after,
        }))
    }
}

/// `[classes]`: a table for each class that sets anything.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawClasses {
    realtime: RawClass,
    interactive: RawClass,
    background: RawClass,
}

/// `[classes.<class>]`; a missing key takes the class's default.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawClass {
    max_reply_tokens: Option<NonZeroU32>,
    max_in_flight: Option<NonZeroUsize>,
    upload_timeout_s: Option<Seconds>,
    queue_timeout_s: Option<Seconds>,
    headers_timeout_s: Option<Seconds>,
    first_content_timeout_s: Option<Seconds>,
    idle_timeout_s: Option<Seconds>,
    total_timeout_s: Option<Seconds>,
    first_content_objective_s: Option<Seconds>,
}

impl RawClasses {
    /// Each class's configuration, strictest first.
    fn validate(self, headers_timeout: Duration) -> [ClassConfig; 3] {
        [
            (SloClass::Realtime, self.realtime),
            (SloClass::Interactive, self.interactive),
            (SloClass::Background, self.background),
        ]
        .map(|(class, set)| {
            let default = ClassConfig::defaults(class);
            let or = |set: Option<Seconds>, default| set.map_or(default, |Seconds(set)| set);
            ClassConfig {
                max_reply_tokens: set.max_reply_tokens.map(NonZeroU32::get),
                max_in_flight: set
                    .max_in_flight
                    .map_or(default.max_in_flight, NonZeroUsize::get),
                upload_timeout: or(set.upload_timeout_s, default.upload_timeout),
                queue_timeout: or(set.queue_timeout_s, default.queue_timeout),
                headers_timeout: or(set.headers_timeout_s, headers_timeout),
                first_content_timeout: or(
                    set.first_content_timeout_s,
                    default.first_content_timeout,
                ),
                idle_timeout: or(set.idle_timeout_s, default.idle_timeout),
                total_timeout: or(set.total_timeout_s, default.total_timeout),
                first_content_objective: set
                    .first_content_objective_s
                    .map(|Seconds(set)| set)
                    .or(default.first_content_objective),
            }
        })
    }
}

/// A `[tenants.<name>]` table.
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawTenant {
    keys_sha256: Vec<Hex32>,
    trusted: bool,
    allow_class_header: bool,
    default_class: SloClass,
    /// Defaults to `default_class`: a tenant gets no stricter class unless the file says so.
    max_class: Option<SloClass>,
    max_in_flight: usize,
}

impl Default for RawTenant {
    fn default() -> Self {
        Self {
            keys_sha256: Vec::new(),
            trusted: false,
            allow_class_header: false,
            default_class: SloClass::default(),
            max_class: None,
            // Half of max_in_flight's default: one tenant's flood leaves the others room.
            max_in_flight: 512,
        }
    }
}

/// The tenants, in their names' order: at least one, and no API key digest listed twice.
fn tenants(raw: BTreeMap<String, RawTenant>) -> Result<Vec<TenantConfig>, String> {
    if raw.is_empty() {
        return Err("no [tenants.<name>] table".into());
    }
    let mut digests = HashSet::new();
    let mut tenants = Vec::with_capacity(raw.len());
    for (name, raw) in raw {
        let name = valid_name("tenants", name)?;
        let max_class = raw.max_class.unwrap_or(raw.default_class);
        // Classes order from strictest (realtime) to most lenient (background).
        if raw.default_class < max_class {
            return Err(format!(
                "tenants.{name}: default_class {} is stricter than max_class {max_class}",
                raw.default_class
            ));
        }
        if raw.max_in_flight == 0 {
            return Err(format!("tenants.{name}.max_in_flight must be positive"));
        }
        let keys_sha256: Vec<[u8; 32]> = raw.keys_sha256.iter().map(|digest| digest.0).collect();
        if !keys_sha256.iter().all(|digest| digests.insert(*digest)) {
            return Err(format!("tenants.{name}: an API key digest is listed twice"));
        }
        tenants.push(TenantConfig {
            name,
            keys_sha256,
            trusted: raw.trusted,
            allow_class_header: raw.allow_class_header,
            default_class: raw.default_class,
            max_class,
            max_in_flight: raw.max_in_flight,
        });
    }
    Ok(tenants)
}

/// A tenant's or a node's name, which metric labels carry.
fn valid_name(what: &str, name: String) -> Result<String, String> {
    let valid = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
    if (1..=64).contains(&name.len()) && name.chars().all(valid) {
        Ok(name)
    } else {
        Err(format!(
            "{what}: the name {name:?} must be 1 to 64 characters from [A-Za-z0-9._-]"
        ))
    }
}

/// A `[[listen]]` entry.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawListen {
    tcp: Option<SocketAddr>,
    unix: Option<PathBuf>,
    tenant: Option<String>,
}

/// The listeners: at least one, and every tenant reachable, by an API key or a listener that names it.
fn listeners(raw: Vec<RawListen>, tenants: &[TenantConfig]) -> Result<Vec<Listen>, String> {
    if raw.is_empty() {
        return Err("no [[listen]] entry".into());
    }
    let mut listeners = Vec::with_capacity(raw.len());
    for (i, raw) in raw.into_iter().enumerate() {
        let listen = raw.validate(tenants);
        listeners.push(listen.map_err(|cause| format!("listen[{i}]: {cause}"))?);
    }
    for tenant in tenants {
        let named = |listen: &Listen| listen.tenant.as_ref() == Some(&tenant.name);
        if tenant.keys_sha256.is_empty() && !listeners.iter().any(named) {
            return Err(format!(
                "tenants.{}: no API key and no listener names it, so no request can reach it",
                tenant.name
            ));
        }
    }
    Ok(listeners)
}

impl RawListen {
    fn validate(self, tenants: &[TenantConfig]) -> Result<Listen, String> {
        let addr = match (self.tcp, self.unix) {
            (Some(addr), None) if !addr.ip().is_loopback() => {
                return Err(format!(
                    "tcp {addr} is not a loopback address: the gateway has no TLS, so API keys would cross the \
                     network in cleartext"
                ));
            }
            (Some(_), None) if self.tenant.is_some() => {
                return Err(
                    "a TCP listener cannot name a tenant, because other users of the host can reach it; give the \
                     tenant an API key instead"
                        .into(),
                );
            }
            (Some(addr), None) => ListenAddr::Tcp(addr),
            (None, Some(path)) if path.is_absolute() => ListenAddr::Unix(path),
            (None, Some(path)) => {
                return Err(format!("unix path {} is not absolute", path.display()));
            }
            _ => return Err("set exactly one of tcp or unix".into()),
        };
        if let Some(name) = &self.tenant
            && !tenants.iter().any(|tenant| tenant.name == *name)
        {
            return Err(format!("unknown tenant {name:?}"));
        }
        Ok(Listen {
            addr,
            tenant: self.tenant,
        })
    }
}

/// 32 bytes as 64 hexadecimal digits: a key's digest, or the cache-salt secret.
#[derive(Deserialize)]
#[serde(try_from = "String")]
struct Hex32([u8; 32]);

impl TryFrom<String> for Hex32 {
    type Error = &'static str;

    fn try_from(hex: String) -> Result<Self, Self::Error> {
        const EXPECTED: &str = "expected 64 hex characters, 32 bytes";
        if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(EXPECTED);
        }
        let mut bytes = [0u8; 32];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).map_err(|_| EXPECTED)?;
        }
        Ok(Self(bytes))
    }
}

/// Reads `cache_salt_secret_file`. A salt anyone could compute from the tenant's name would let a client that reaches
/// the engine directly probe another tenant's prefix cache.
fn cache_salt_secret(path: Option<PathBuf>) -> Result<CacheSaltSecret, String> {
    let path = path.ok_or(
        "no cache_salt_secret_file: name a file of 32 random bytes in hex, mode 600, from which the tenants' cache \
         salts are derived",
    )?;
    private_file(&path)
        .and_then(|text| Ok(Hex32::try_from(text.trim().to_owned())?))
        .map(|Hex32(secret)| CacheSaltSecret(secret))
        .map_err(|cause| format!("cache_salt_secret_file {}: {cause}", path.display()))
}

/// Reads `metrics_key_file`: one key on one line. Every user of the host reaches loopback, and the metrics name the
/// tenants and their traffic, so a gateway with a `tcp` listener needs one.
fn metrics_key(path: Option<PathBuf>, tcp: bool) -> Result<Option<MetricsKey>, String> {
    let Some(path) = path else {
        return if tcp {
            Err(
                "no metrics_key_file: a TCP listener serves /metrics to every user of the host; name a file of one \
                 key, mode 600, that GET /metrics asks for there"
                    .into(),
            )
        } else {
            Ok(None)
        };
    };
    let fail = |cause: String| format!("metrics_key_file {}: {cause}", path.display());
    let text = private_file(&path).map_err(fail)?;
    let key = text.trim();
    if key.is_empty() || key.contains(char::is_whitespace) {
        return Err(fail("expected one key on one line".into()));
    }
    Ok(Some(MetricsKey(Sha256::digest(key).into())))
}

/// The text of a file that only its owner may open.
fn private_file(path: &Path) -> Result<String, String> {
    if !path.is_absolute() {
        return Err("not an absolute path".into());
    }
    let metadata = std::fs::metadata(path).map_err(|err| err.to_string())?;
    let mode = metadata.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        return Err(format!(
            "mode {mode:o} lets other users open it; make it 600"
        ));
    }
    std::fs::read_to_string(path).map_err(|err| err.to_string())
}
