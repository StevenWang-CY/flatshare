use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::LazyLock;
use std::time::Instant;

use sha2::{Digest, Sha256};

use super::*;
use crate::deadline::Deadlines;

/// SHA-256 of "foo".
const KEY: &str = "2c26b46b68ffc68ff99b453c1d30413413422d706483bfa0f98a5e886266e7ae";

/// The bytes 0 to 31, in hex.
const SECRET: &str = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";

/// The two private files of the configurations below, which each test process writes anew.
static SECRET_FILE: LazyLock<PathBuf> = LazyLock::new(|| shared_file("cache-salt-secret", SECRET));
static METRICS_FILE: LazyLock<PathBuf> =
    LazyLock::new(|| shared_file("metrics-key", "metrics-key"));

fn shared_file(name: &str, line: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("flatshare-gw-config-test-{name}"));
    let staged = path.with_extension(std::process::id().to_string());
    write(&staged, &format!("{line}\n"), 0o600);
    std::fs::rename(&staged, &path).unwrap();
    path
}

fn write(path: &Path, text: &str, mode: u32) {
    std::fs::write(path, text).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
}

fn from_toml(text: &str) -> Result<Config, String> {
    Config::from_toml(text).map_err(|err| err.to_string())
}

/// The keys that name the two private files.
fn secrets(salt: &Path, metrics: &Path) -> String {
    format!(
        "cache_salt_secret_file = \"{}\"\nmetrics_key_file = \"{}\"\n",
        salt.display(),
        metrics.display()
    )
}

/// A configuration of `keys`, a TCP listener and the tenant `a`, whose table `tables` goes on.
fn listening(keys: &str, tables: &str) -> Result<Config, String> {
    from_toml(&format!(
        "{}{keys}\n[[listen]]\ntcp = \"127.0.0.1:0\"\n[tenants.a]\nkeys_sha256 = [\"{KEY}\"]\n{tables}",
        secrets(&SECRET_FILE, &METRICS_FILE)
    ))
}

/// The same in front of one engine.
fn config(keys: &str, tables: &str) -> Result<Config, String> {
    listening(
        &format!("upstream = \"http://127.0.0.1:18000\"\n{keys}"),
        tables,
    )
}

fn assert_refused(parsed: Result<Config, String>, cause: &str) {
    match parsed {
        Ok(_) => panic!("accepted, not refused for: {cause}"),
        Err(err) => assert!(err.contains(cause), "{cause}: {err}"),
    }
}

const fn s(seconds: u64) -> Duration {
    Duration::from_secs(seconds)
}

fn deadlines(config: &Config, class: SloClass) -> [Duration; 6] {
    let class = config.class(class);
    [
        class.upload_timeout,
        class.queue_timeout,
        class.headers_timeout,
        class.first_content_timeout,
        class.idle_timeout,
        class.total_timeout,
    ]
}

const CANARY: Canary = Canary {
    interval: s(30),
    timeout: s(60),
    degraded_after: 3,
};

#[test]
fn a_short_file_takes_the_defaults() {
    let config = config("", "").unwrap();
    let Upstreams::One(upstream) = &config.upstreams else {
        panic!("{:?}", config.upstreams)
    };
    assert_eq!(upstream.to_string(), "http://127.0.0.1:18000");
    assert_eq!(config.engine.idle_timeout, s(4));
    assert_eq!(
        config.engine.priority,
        PrioritySignals {
            vllm_header: true,
            ..PrioritySignals::default()
        }
    );
    assert_eq!(config.engine.canary, Some(CANARY));
    assert_eq!(config.admission, None);
    assert_eq!(
        [
            config.max_body_bytes,
            config.max_buffered_body_bytes,
            config.max_in_flight,
            config.max_queued,
            config.max_choices as usize,
            config.stream_buffer_frames,
            config.event_dedup_capacity,
        ],
        [32 << 20, 256 << 20, 1024, 256, 1, 64, 100_000]
    );
    assert_eq!(
        [
            config.stall_timeout,
            config.drain_timeout,
            config.background_drain,
            config.event_dedup_ttl
        ],
        [s(30), s(30), s(5), s(600)]
    );
    let tenant = &config.tenants[0];
    assert_eq!(
        (tenant.trusted, tenant.default_class, tenant.max_class),
        (false, SloClass::Interactive, SloClass::Interactive)
    );
    assert_eq!(tenant.max_in_flight, 512);
    assert_eq!(tenant.keys_sha256[0][..2], [0x2c, 0x26]);
    let classes = &config.classes;
    assert_eq!(classes.each_ref().map(|c| c.max_in_flight), [128, 256, 512]);
    assert_eq!(classes.each_ref().map(|c| c.max_reply_tokens), [None; 3]);
    assert_eq!(
        classes.each_ref().map(|c| c.first_content_objective),
        [Some(Duration::from_millis(250)), None, None]
    );
    assert_eq!(
        SloClass::ALL.map(|class| deadlines(&config, class)),
        [
            [s(60), s(120), s(600), s(60), s(30), s(300)],
            [s(60), s(120), s(600), s(600), s(600), s(1800)],
            [s(60), s(120), s(600), s(600), s(600), s(3600)],
        ]
    );
}

#[test]
fn each_key_sets_its_own_value() {
    let set = config(
        "headers_timeout_s = 90\nmax_in_flight = 9\nmax_queued = 4\nmax_choices = 4\ndrain_timeout_s = 10\n\
         background_drain_s = 10\nupstream_priority = [\"smg-header\", \"body\"]",
        "max_in_flight = 3\n[canary]\ninterval_s = 5\ndegraded_after = 1\n\
         [classes.realtime]\nmax_reply_tokens = 48\n\
         [classes.interactive]\nfirst_content_objective_s = 2\n\
         [classes.background]\nmax_in_flight = 2\nheaders_timeout_s = 30\nidle_timeout_s = 2.5\ntotal_timeout_s = 7200",
    )
    .unwrap();
    assert_eq!(
        (set.max_in_flight, set.max_queued, set.max_choices),
        (9, 4, 4)
    );
    assert_eq!(set.tenants[0].max_in_flight, 3);
    assert_eq!(set.background_drain, set.drain_timeout);
    assert_eq!(
        set.engine.priority,
        PrioritySignals {
            vllm_header: false,
            body: true,
            smg_header: true
        }
    );
    assert_eq!(
        set.engine.canary,
        Some(Canary {
            interval: s(5),
            degraded_after: 1,
            ..CANARY
        })
    );
    let classes = &set.classes;
    assert_eq!(classes.each_ref().map(|c| c.max_in_flight), [128, 256, 2]);
    assert_eq!(
        classes.each_ref().map(|c| c.max_reply_tokens),
        [Some(48), None, None]
    );
    assert_eq!(classes[1].first_content_objective, Some(s(2)));
    // The top-level headers_timeout_s is every class's unless a class sets its own.
    assert_eq!(classes[0].headers_timeout, s(90));
    assert_eq!(
        deadlines(&set, SloClass::Background),
        [
            s(60),
            s(120),
            s(30),
            s(600),
            Duration::from_millis(2500),
            s(7200)
        ]
    );

    let none = config("upstream_priority = []\nbackground_drain_s = 0", "").unwrap();
    assert_eq!(none.engine.priority, PrioritySignals::default());
    assert_eq!(none.background_drain, Duration::ZERO);
    // Switched off, the canary's other keys may stay.
    let off = config("", "[canary]\nenabled = false\ninterval_s = 0").unwrap();
    assert_eq!(off.engine.canary, None);
}

#[test]
fn mistakes_are_refused_with_their_cause() {
    for (keys, tables, cause) in [
        ("stall_timeout = 5", "", "unknown field `stall_timeout`"),
        (
            "stall_timeout_s = 0",
            "",
            "0.0 is not a positive number of seconds",
        ),
        ("max_in_flight = 0", "", "max_in_flight must be positive"),
        ("max_queued = 0", "", "max_queued must be positive"),
        ("max_choices = 0", "", "max_choices must be positive"),
        (
            "max_body_bytes = 1000\nmax_buffered_body_bytes = 999",
            "",
            "max_buffered_body_bytes (999) must be at least max_body_bytes (1000)",
        ),
        (
            "background_drain_s = 31",
            "",
            "background_drain_s must be a number of seconds from 0 to drain_timeout_s (30)",
        ),
        (
            "drain_timeout_s = 2\nbackground_drain_s = 3",
            "",
            "from 0 to drain_timeout_s (2)",
        ),
        ("background_drain_s = -1", "", "from 0 to drain_timeout_s"),
        (
            "upstream_priority = [\"body\", \"body\"]",
            "",
            "lists a signal twice",
        ),
        (
            "upstream_priority = [\"sglang\"]",
            "",
            "unknown variant `sglang`",
        ),
        (
            "",
            "max_in_flight = 0",
            "tenants.a.max_in_flight must be positive",
        ),
        (
            "",
            "default_class = \"realtime\"\nmax_class = \"interactive\"",
            "tenants.a: default_class realtime is stricter than max_class interactive",
        ),
        ("", "[tenants.b]", "no API key and no listener"),
        ("", "[tenants.b]\nkeys_sha256 = [\"abc\"]", "64 hex"),
        (
            "",
            &format!("[tenants.b]\nkeys_sha256 = [\"{KEY}\"]"),
            "tenants.b: an API key digest is listed twice",
        ),
        (
            "",
            "[[listen]]\ntcp = \"127.0.0.1:1\"\ntenant = \"a\"",
            "listen[1]: a TCP listener cannot name a tenant",
        ),
        (
            "",
            "[[listen]]\nunix = \"relative.sock\"\ntenant = \"a\"",
            "listen[1]: unix path relative.sock is not absolute",
        ),
        (
            "",
            "[[listen]]\nunix = \"/run/gw.sock\"\ntenant = \"b\"",
            "unknown tenant \"b\"",
        ),
        (
            "",
            "[classes.urgent]\nmax_reply_tokens = 1",
            "unknown field `urgent`",
        ),
        (
            "",
            "[classes.realtime]\nmax_tokens = 1",
            "unknown field `max_tokens`",
        ),
        (
            "",
            "[classes.realtime]\nmax_in_flight = 0",
            "max_in_flight = 0",
        ),
        (
            "",
            "[classes.interactive]\nmax_reply_tokens = 0",
            "max_reply_tokens = 0",
        ),
        (
            "",
            "[classes.realtime]\nidle_timeout_s = 0",
            "idle_timeout_s = 0",
        ),
        (
            "",
            "[classes.interactive]\nupload_timeout_s = -1",
            "upload_timeout_s = -1",
        ),
        (
            "",
            "[classes.realtime]\nfirst_content_objective_s = 0",
            "first_content_objective_s = 0",
        ),
        (
            "",
            "[canary]\ndegraded_after = 0",
            "canary.degraded_after must be positive",
        ),
        (
            "",
            "[canary]\ntimeout_s = 0",
            "canary.timeout_s: 0.0 is not a positive",
        ),
        (
            "",
            "[canary]\nroute = \"/v1/completions\"",
            "unknown field `route`",
        ),
        ("", "[placement]\nidle_s = 1", "[placement] needs [[nodes]]"),
    ] {
        assert_refused(config(keys, tables), cause);
    }
    let files = secrets(&SECRET_FILE, &METRICS_FILE);
    let upstream = "upstream = \"http://127.0.0.1:18000\"";
    let listen = "[[listen]]\ntcp = \"127.0.0.1:0\"";
    assert_refused(
        from_toml(&format!("{files}{upstream}\n{listen}")),
        "no [tenants",
    );
    let tenant = format!("[tenants.a]\nkeys_sha256 = [\"{KEY}\"]");
    assert_refused(
        from_toml(&format!("{files}{upstream}\n{tenant}")),
        "no [[listen]]",
    );
}

#[test]
fn every_duration_is_at_most_1e9_seconds_well_inside_the_clock() {
    // At the bound, a class's deadlines are all points in time.
    let longest = config(
        "",
        "[classes.background]\nupload_timeout_s = 1e9\nqueue_timeout_s = 1e9\nheaders_timeout_s = 1e9\n\
         first_content_timeout_s = 1e9\nidle_timeout_s = 1e9\ntotal_timeout_s = 1e9",
    )
    .unwrap();
    let (class, now) = (SloClass::Background, Instant::now());
    let deadlines = Deadlines::new(class, longest.class(class), now);
    let (total, _) = deadlines.total();
    assert_eq!(total - now, s(1_000_000_000));
    for (at, _) in [
        deadlines.upload(),
        deadlines.queue(now),
        deadlines.headers(now),
        deadlines.first_frame(),
        deadlines.next_frame(now),
    ] {
        assert_eq!(at, total);
    }
    // Past it, 1e19 s would load and then panic each request of the class, or the placements' expiry.
    for parsed in [
        config("", "[classes.background]\ntotal_timeout_s = 1e19"),
        config("stall_timeout_s = 1.000001e9", ""),
        config("", "[canary]\ninterval_s = 1e19"),
        listening("", &format!("{TWO_NODES}[placement]\nidle_s = 1e19")),
    ] {
        assert_refused(parsed, "is not a positive number of seconds, at most 1e9");
    }
}

const TWO_NODES: &str = r#"
[[nodes]]
name = "a"
upstream = "unix:/run/a-engine.sock"
stt = "unix:/run/a-stt.sock"
tts = "unix:/run/a-tts.sock"
max_agents = 4

[[nodes]]
name = "b"
upstream = "unix:/run/b-engine.sock"
roles = ["background"]
max_calls = 0
"#;

/// The nodes of a configuration that has them, and their placement.
fn nodes(tables: &str) -> (Vec<NodeConfig>, Placement) {
    match listening("", tables).unwrap().upstreams {
        Upstreams::Nodes(nodes, placement) => (nodes, placement),
        one => panic!("{one:?}"),
    }
}

#[test]
fn nodes_take_both_roles_two_calls_and_the_placements_defaults() {
    let (two, placement) = nodes(TWO_NODES);
    let unix = |path: &str| UpstreamAddr::Unix(path.into());
    let a = NodeConfig {
        name: "a".into(),
        upstream: unix("/run/a-engine.sock"),
        realtime: true,
        background: true,
        max_calls: 2,
        max_agents: Some(4),
        stt: Some(unix("/run/a-stt.sock")),
        tts: Some(unix("/run/a-tts.sock")),
        draining: false,
    };
    // A node without calls needs no bound on its agents and no speech servers.
    let b = NodeConfig {
        name: "b".into(),
        upstream: unix("/run/b-engine.sock"),
        realtime: false,
        max_calls: 0,
        max_agents: None,
        stt: None,
        tts: None,
        ..a.clone()
    };
    assert_eq!(two, [a.clone(), b.clone()]);
    let default = Placement {
        idle: s(300),
        health_interval: s(1),
        health_timeout: s(1),
        unhealthy_after: NonZeroU32::new(3).unwrap(),
        healthy_after: NonZeroU32::new(2).unwrap(),
        failover_background_max_in_flight: 0,
        calls: CallPlacement::Spread,
    };
    assert_eq!(placement, default);

    let (two, placement) = nodes(&format!(
        "{}[placement]\nidle_s = 60\nhealth_interval_s = 0.5\nunhealthy_after = 5\n\
         failover_background_max_in_flight = 2\ncalls = \"fill\"",
        TWO_NODES.replace(
            "max_agents = 4",
            "max_agents = \"unbounded\"\ndraining = true"
        )
    ));
    let a = NodeConfig {
        max_agents: None,
        draining: true,
        ..a
    };
    assert_eq!(two, [a, b]);
    assert_eq!(
        placement,
        Placement {
            idle: s(60),
            health_interval: Duration::from_millis(500),
            unhealthy_after: NonZeroU32::new(5).unwrap(),
            failover_background_max_in_flight: 2,
            calls: CallPlacement::Fill,
            ..default
        }
    );
}

#[test]
fn mistakes_in_the_nodes_are_refused_with_their_cause() {
    let node = |name: &str, keys: &str| {
        format!("[[nodes]]\nname = \"{name}\"\nupstream = \"unix:/run/{name}.sock\"\n{keys}\n")
    };
    // A node with both roles, bounded, so that each case below fails for its own cause.
    let bounded = |name: &str, keys: &str| node(name, &format!("max_agents = 4\n{keys}"));
    let both = format!("{}{}", bounded("a", ""), bounded("b", ""));
    for (keys, nodes, cause) in [
        (
            "upstream = \"http://127.0.0.1:18000\"",
            both.clone(),
            "set upstream or [[nodes]], not both",
        ),
        (
            "",
            format!("{both}[admission]\npolicy = \"static-cap\"\nbackground_max_in_flight = 1"),
            "an [admission] policy is for one upstream",
        ),
        (
            "",
            format!("{}{}", bounded("a", ""), bounded("a", "")),
            "nodes: \"a\" is named twice",
        ),
        (
            "",
            format!(
                "{}[[nodes]]\nname = \"b\"\nupstream = \"unix:/run/a.sock\"\nmax_agents = 4",
                bounded("a", "")
            ),
            "nodes.b.upstream is nodes.a's",
        ),
        ("", node("a b", ""), "nodes: the name \"a b\" must be"),
        ("", node("a", "roles = []"), "nodes.a.roles must name"),
        (
            "",
            node("a", "roles = [\"realtime\", \"realtime\"]"),
            "nodes.a.roles must name",
        ),
        (
            "",
            node("a", "roles = [\"realtime\"]"),
            "no node has the background role",
        ),
        (
            "",
            node("a", "max_calls = 0"),
            "nodes.a.max_calls must be positive",
        ),
        (
            "",
            bounded("a", "tts = \"http://127.0.0.1:9000/tts\""),
            "\"http://127.0.0.1:9000/tts\": expected",
        ),
        (
            "",
            node("a", "speech = \"unix:/x\""),
            "unknown field `speech`",
        ),
        // The bound on the agents beside a node's calls.
        (
            "",
            node("a", ""),
            "nodes.a.max_agents must be set for a node with both roles",
        ),
        ("", node("a", "max_agents = 0"), "expected a positive count"),
        (
            "",
            node("a", "max_agents = -1"),
            "expected a positive count",
        ),
        ("", node("a", "max_agents = \"many\""), "or \"unbounded\""),
        (
            "",
            node("a", "roles = [\"realtime\"]\nmax_agents = 2"),
            "nodes.a.max_agents is for a node with the background role",
        ),
        (
            "",
            format!("{both}[placement]\nunhealthy_after = 0"),
            "unhealthy_after = 0",
        ),
        ("", format!("{both}[placement]\nidle_s = 0"), "idle_s = 0"),
        (
            "",
            format!("{both}[placement]\ncalls = \"pack\""),
            "unknown variant `pack`, expected `spread` or `fill`",
        ),
    ] {
        assert_refused(listening(keys, &nodes), cause);
    }
}

#[test]
fn an_upstream_is_a_tcp_address_or_a_unix_socket() {
    let upstream = |value: &str| {
        listening(&format!("upstream = \"{value}\""), "").map(|config| config.upstreams)
    };
    for (value, addr) in [
        (
            "unix:/run/engine.sock",
            UpstreamAddr::Unix("/run/engine.sock".into()),
        ),
        (
            "http://127.0.0.1:18000",
            UpstreamAddr::Tcp("127.0.0.1:18000".parse().unwrap()),
        ),
    ] {
        // The start line and the errors name it as it was written.
        assert_eq!(addr.to_string(), value);
        assert_eq!(upstream(value), Ok(Upstreams::One(addr)));
    }
    let long = format!("unix:/{}", "s".repeat(200));
    let socket = "or unix: and an absolute socket path";
    for (value, cause) in [
        (
            "https://engine:8000/v1",
            "expected http://host:port with no path",
        ),
        ("unix:relative.sock", socket),
        ("unix:", socket),
        ("unix://engine/x.sock", socket),
        ("http+unix://%2Frun%2Fx.sock", socket),
        (&*long, "the path is too long for a Unix socket address"),
    ] {
        let err = upstream(value).unwrap_err();
        assert!(
            err.starts_with(&format!("upstream: {value:?}: ")) && err.contains(cause),
            "{err}"
        );
    }
}

#[test]
fn the_secret_and_the_metrics_key_are_private_files() {
    let config = config("", "").unwrap();
    let bytes = CacheSaltSecret(std::array::from_fn(|i| i as u8));
    assert_eq!(config.cache_salt_secret, bytes);
    // Of the metrics key only the SHA-256 is kept, and neither is ever printed.
    let key = MetricsKey(Sha256::digest("metrics-key").into());
    assert_eq!(config.metrics_key.as_ref(), Some(&key));
    assert_eq!(
        format!("{bytes:?} {key:?}"),
        "CacheSaltSecret(..) MetricsKey(..)"
    );

    let dir = std::env::temp_dir().join(format!("flatshare-gw-secrets-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("directory")).unwrap();
    std::fs::set_permissions(
        dir.join("directory"),
        std::fs::Permissions::from_mode(0o700),
    )
    .unwrap();
    let file = |name: &str, text: &str, mode: u32| {
        write(&dir.join(name), text, mode);
        dir.join(name)
    };
    let with = |files: &str, listen: &str| {
        from_toml(&format!(
            "upstream = \"http://127.0.0.1:18000\"\n{files}\n[[listen]]\n{listen}\n[tenants.a]\n\
             keys_sha256 = [\"{KEY}\"]"
        ))
    };
    let tcp = "tcp = \"127.0.0.1:0\"";
    // Each of the two refuses a file that others may open, one that cannot be read and a relative path.
    for (path, cause) in [
        (
            file("readable", SECRET, 0o644),
            "mode 644 lets other users open it; make it 600",
        ),
        (file("group", SECRET, 0o640), "mode 640 lets other users"),
        (dir.join("missing"), "No such file or directory"),
        (dir.join("directory"), "Is a directory"),
        (PathBuf::from("relative/secret"), "not an absolute path"),
    ] {
        for (key, files) in [
            ("cache_salt_secret_file", secrets(&path, &METRICS_FILE)),
            ("metrics_key_file", secrets(&SECRET_FILE, &path)),
        ] {
            let err = with(&files, tcp).unwrap_err();
            let named = format!("{key} {}: ", path.display());
            assert!(err.starts_with(&named) && err.contains(cause), "{err}");
        }
    }
    let short = file("short", &SECRET[2..], 0o600);
    assert_refused(
        with(&secrets(&short, &METRICS_FILE), tcp),
        "expected 64 hex characters",
    );
    for text in ["\n", "k1 k2\n"] {
        let path = file("not-a-key", text, 0o600);
        assert_refused(
            with(&secrets(&SECRET_FILE, &path), tcp),
            "expected one key on one line",
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();

    assert_refused(with("", tcp), "no cache_salt_secret_file");
    // Only a TCP listener needs a metrics key: a Unix socket's file mode keeps other users out.
    let salt = format!("cache_salt_secret_file = \"{}\"", SECRET_FILE.display());
    let unix = "unix = \"/run/user/1007/flatshare/gateway.sock\"\ntenant = \"a\"";
    assert_eq!(with(&salt, unix).unwrap().metrics_key, None);
    assert_refused(
        with(&salt, tcp),
        "no metrics_key_file: a TCP listener serves /metrics",
    );
}

#[test]
fn a_tcp_listener_binds_loopback() {
    let listen = |tcp: &str| config("", &format!("[[listen]]\ntcp = \"{tcp}\""));
    for tcp in ["0.0.0.0:18080", "[::]:18080", "192.0.2.7:18080"] {
        let cause = format!("listen[1]: tcp {tcp} is not a loopback address");
        assert_refused(listen(tcp), &cause);
    }
    for tcp in ["127.0.0.1:18080", "127.0.0.2:18080", "[::1]:18080"] {
        let addr = ListenAddr::Tcp(tcp.parse().unwrap());
        assert_eq!(listen(tcp).unwrap().listeners[1].addr, addr);
    }
}

const DEPLOY_EXAMPLE: &str = include_str!("../../../../deploy/cyan/gateway.example.toml");

/// The deploy example with its placeholders filled in.
fn deploy_example() -> String {
    // SHA-256 of "bar".
    let other = "fcde2b2edba56bf408601fb721fe9b5c338d10ee429ea04fae5511b68fbf8fb9";
    DEPLOY_EXAMPLE
        .replace("<sha256 of the agents key>", KEY)
        .replace("<sha256 of the bench key>", other)
        .replace(
            "<home>/.config/flatshare/cache-salt-secret",
            &SECRET_FILE.display().to_string(),
        )
        .replace(
            "<home>/.config/flatshare/metrics-key",
            &METRICS_FILE.display().to_string(),
        )
}

#[test]
fn the_deploy_example_is_valid_once_its_placeholders_are_filled_in() {
    assert_refused(from_toml(DEPLOY_EXAMPLE), "64 hex");
    let config = from_toml(&deploy_example()).unwrap();
    let unix = ListenAddr::Unix("/run/user/1007/flatshare/gateway.sock".into());
    assert_eq!(config.listeners[1].addr, unix);
    assert_eq!(config.listeners[1].tenant.as_deref(), Some("voice"));
    let tenants: Vec<_> = config
        .tenants
        .iter()
        .map(|t| (t.name.as_str(), t.trusted, t.default_class, t.max_class))
        .collect();
    use SloClass::*;
    assert_eq!(
        tenants,
        [
            ("agents", true, Background, Interactive),
            ("bench", false, Background, Background),
            ("voice", true, Realtime, Realtime),
        ]
    );
}

/// The keys are those that serde names when it refuses one it does not know.
#[test]
fn the_readme_describes_every_key() {
    const README: &str = include_str!("../../README.md");
    for table in [
        "",
        "[[listen]]",
        "[tenants.a]",
        "[classes.realtime]",
        "[canary]",
        "[[nodes]]",
        "[placement]",
    ] {
        let refused = from_toml(&format!("{table}\nno_such_key = 1")).unwrap_err();
        let (_, keys) = refused.split_once("expected one of ").expect(&refused);
        for key in keys.split('`').skip(1).step_by(2) {
            let named = [format!("`{key}`"), format!("{key}]`"), format!(" {key}`")];
            let tables = [format!("[{key}]"), format!("[{key}.")];
            assert!(
                named
                    .iter()
                    .chain(&tables)
                    .any(|name| README.contains(name)),
                "{table} {key}"
            );
        }
    }
}

/// Every configuration of the evaluation, merged into the deploy example as `flatshare-bench e2 run` merges it into
/// the GPU node's own file, is one this build takes. A key renamed here would otherwise show only when the gateway
/// failed to start there.
#[test]
fn every_configuration_of_the_evaluation_is_valid_over_the_deploy_example() {
    // Tables merge key by key, and any other value replaces.
    fn merge(base: &mut toml::Table, overlay: &toml::Table) {
        for (key, value) in overlay {
            match (base.get_mut(key), value) {
                (Some(toml::Value::Table(base)), toml::Value::Table(overlay)) => {
                    merge(base, overlay);
                }
                _ => {
                    base.insert(key.clone(), value.clone());
                }
            }
        }
    }
    let arms = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/e2/arms");
    let mut checked = 0;
    for entry in std::fs::read_dir(&arms).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("toml") {
            continue; // the folder's README
        }
        let arm: toml::Table = std::fs::read_to_string(&path).unwrap().parse().unwrap();
        let Some(toml::Value::Table(overlay)) = arm.get("gateway") else {
            continue;
        };
        let mut config: toml::Table = deploy_example().parse().unwrap();
        merge(&mut config, overlay);
        if let Err(err) = from_toml(&toml::to_string(&config).unwrap()) {
            panic!("{}: {err}", path.display());
        }
        checked += 1;
    }
    assert!(checked > 0, "no configuration has a [gateway] table");
}
