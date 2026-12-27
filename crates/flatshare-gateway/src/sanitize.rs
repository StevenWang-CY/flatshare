//! A request's headers: what the gateway removes from a client's, the class and the session it resolves from them, and
//! what it sets for the engine. The names come from `flatshare_proto::headers`.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};

use flatshare_proto::headers;
use flatshare_proto::{SessionId, SloClass, UnknownClass};
use http::header::{self, HeaderMap, HeaderName, HeaderValue};
use sha2::{Digest, Sha256};

use crate::auth::Tenant;
use crate::config::PrioritySignals;
use crate::metrics::Metrics;
use crate::util::{hex, random_hex};

static SESSION_ID: HeaderName = HeaderName::from_static(headers::SESSION_ID);
static VLLM_PRIORITY: HeaderName = HeaderName::from_static(headers::VLLM_PRIORITY);
static SMG_PRIORITY: HeaderName = HeaderName::from_static(headers::SMG_PRIORITY);
pub(crate) static REQUEST_ID: HeaderName = HeaderName::from_static(headers::REQUEST_ID);
pub(crate) static RESOLVED_SESSION_ID: HeaderName =
    HeaderName::from_static(headers::RESOLVED_SESSION_ID);

/// The `x-flatshare-` headers counted under their own name when removed. The label of every other is
/// [`OTHER_FLATSHARE_HEADER`], which keeps the number of labels bounded.
const NAMED_FLATSHARE_HEADERS: [&str; 2] = [headers::CLASS, headers::RESOLVED_SESSION_ID];
const OTHER_FLATSHARE_HEADER: &str = "x-flatshare-*";

/// Every `field` label of `flatshare_gateway_sanitized_total`.
pub(crate) fn sanitized_fields() -> impl Iterator<Item = &'static str> {
    headers::ENGINE_CONTROL_HEADERS
        .into_iter()
        .chain([headers::REQUEST_ID])
        .chain(NAMED_FLATSHARE_HEADERS)
        .chain([OTHER_FLATSHARE_HEADER])
        .chain(headers::ENGINE_CONTROL_BODY_FIELDS)
}

/// Hop-by-hop headers (RFC 9110 section 7.6.1, plus the legacy `Keep-Alive` and `Proxy-Connection`).
static HOP_BY_HOP: [HeaderName; 8] = [
    header::CONNECTION,
    HeaderName::from_static("keep-alive"),
    HeaderName::from_static("proxy-connection"),
    header::PROXY_AUTHORIZATION,
    header::TE,
    header::TRAILER,
    header::TRANSFER_ENCODING,
    header::UPGRADE,
];

/// Request headers that do not apply to the upstream request: the client's key, in either header an API puts it in; the
/// gateway's host; the length and type of a body the gateway rewrites; and `Expect`, which the gateway answered.
static NOT_FORWARDED: [HeaderName; 6] = [
    header::AUTHORIZATION,
    HeaderName::from_static("x-api-key"),
    header::HOST,
    header::CONTENT_LENGTH,
    header::CONTENT_TYPE,
    header::EXPECT,
];

/// The values a request carries for the gateway itself.
#[derive(Debug, Default)]
pub(crate) struct ClientInputs {
    /// `X-Session-ID`, kept only from a trusted tenant.
    pub session_id: Option<HeaderValue>,
    pub claude_code_session_id: Option<HeaderValue>,
    /// `X-Flatshare-Class`, kept only when the tenant may choose a class.
    pub class: Option<HeaderValue>,
}

/// Removes from `headers` everything the engine must not receive from a client, counts what the client may not set, and
/// returns what the gateway itself reads.
pub(crate) fn sanitize_headers(
    headers: &mut HeaderMap,
    tenant: &Tenant,
    metrics: &Metrics,
) -> ClientInputs {
    let listed = connection_listed(headers);
    let mut inputs = ClientInputs {
        claude_code_session_id: headers.remove(headers::CLAUDE_CODE_SESSION_ID),
        ..ClientInputs::default()
    };
    if tenant.trusted {
        inputs.session_id = headers.remove(&SESSION_ID);
    }
    if tenant.trusted || tenant.allow_class_header {
        inputs.class = headers.remove(headers::CLASS);
    }
    for name in headers::ENGINE_CONTROL_HEADERS
        .into_iter()
        .chain([headers::REQUEST_ID])
    {
        if headers.remove(name).is_some() {
            metrics.sanitized(name);
        }
    }
    let flatshare_headers: Vec<HeaderName> = headers
        .keys()
        .filter(|name| name.as_str().starts_with(headers::FLATSHARE_PREFIX))
        .cloned()
        .collect();
    for name in flatshare_headers {
        headers.remove(&name);
        metrics.sanitized(
            NAMED_FLATSHARE_HEADERS
                .into_iter()
                .find(|known| *known == name.as_str())
                .unwrap_or(OTHER_FLATSHARE_HEADER),
        );
    }
    for name in HOP_BY_HOP.iter().chain(&NOT_FORWARDED).chain(&listed) {
        headers.remove(name);
    }
    inputs
}

/// Removes hop-by-hop headers from an upstream response before it is relayed.
pub(crate) fn strip_hop_by_hop(headers: &mut HeaderMap) {
    let listed = connection_listed(headers);
    for name in HOP_BY_HOP.iter().chain(&listed) {
        headers.remove(name);
    }
}

/// The header names a `Connection` header lists, which are hop-by-hop as well.
fn connection_listed(headers: &HeaderMap) -> Vec<HeaderName> {
    headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .filter_map(|name| HeaderName::from_bytes(name.trim().as_bytes()).ok())
        .collect()
}

/// The request's class: the one asked for, or the tenant's default, clamped to the strictest the tenant may use.
/// Returns whether it was clamped.
pub(crate) fn resolve_class(
    tenant: &Tenant,
    requested: Option<&HeaderValue>,
) -> Result<(SloClass, bool), UnknownClass> {
    let class = match requested {
        Some(value) => value
            .to_str()
            .ok()
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| UnknownClass(String::from_utf8_lossy(value.as_bytes()).into_owned()))?,
        None => tenant.default_class,
    };
    // Classes order from strictest to most lenient, so "stricter than allowed" is "less than".
    Ok(if class < tenant.max_class {
        (tenant.max_class, true)
    } else {
        (class, false)
    })
}

/// The session of a request, by the first present source in PROTOCOL.md's order, and whether it has one: with none the
/// gateway mints a session that no later request can name.
///
/// A trusted tenant's valid session id is used as it is. Anything else is hashed with the tenant's name, so that an
/// untrusted tenant cannot name another's session.
pub(crate) fn resolve_session(
    tenant: &Tenant,
    inputs: &ClientInputs,
    prompt_cache_key: Option<&str>,
) -> (SessionId, bool) {
    let sources = [
        inputs.session_id.as_ref().map(HeaderValue::as_bytes),
        inputs
            .claude_code_session_id
            .as_ref()
            .map(HeaderValue::as_bytes),
        prompt_cache_key.map(str::as_bytes),
    ];
    let Some(raw) = sources.into_iter().flatten().find(|raw| !raw.is_empty()) else {
        return (new_id("m-", &random_hex()), false);
    };
    let own = std::str::from_utf8(raw)
        .ok()
        .filter(|_| tenant.trusted)
        .and_then(|id| SessionId::new(id).ok());
    (
        own.unwrap_or_else(|| hashed_session(&tenant.name, raw)),
        true,
    )
}

fn hashed_session(tenant: &str, raw: &[u8]) -> SessionId {
    let digest = Sha256::new()
        .chain_update(tenant)
        .chain_update([0])
        .chain_update(raw)
        .finalize();
    new_id("h-", &hex(&digest[..16]))
}

fn new_id(prefix: &str, hex: &str) -> SessionId {
    SessionId::new(format!("{prefix}{hex}"))
        .expect("a prefix and hex digits form a valid session id")
}

/// Sets what the gateway tells the engine: the session, the request id, and the class's priority in the headers
/// `signals` names.
pub(crate) fn set_engine_headers(
    headers: &mut HeaderMap,
    session: &SessionId,
    class: SloClass,
    request_id: &HeaderValue,
    signals: PrioritySignals,
) {
    headers.insert(SESSION_ID.clone(), session_header(session));
    set_priority(headers, class, signals);
    headers.insert(REQUEST_ID.clone(), request_id.clone());
}

pub(crate) fn set_priority(headers: &mut HeaderMap, class: SloClass, signals: PrioritySignals) {
    if signals.vllm_header {
        headers.insert(
            VLLM_PRIORITY.clone(),
            HeaderValue::from(class.engine_priority()),
        );
    }
    if signals.smg_header {
        headers.insert(
            SMG_PRIORITY.clone(),
            HeaderValue::from_static(smg_class(class)),
        );
    }
}

/// The SMG class of an SLO class. SMG's fourth class, `default`, is what it gives a request without one.
fn smg_class(class: SloClass) -> &'static str {
    match class {
        SloClass::Realtime => "system",
        SloClass::Interactive => "interactive",
        SloClass::Background => "bulk",
    }
}

pub(crate) fn session_header(session: &SessionId) -> HeaderValue {
    HeaderValue::from_str(session.as_str()).expect("session ids are header-safe")
}

/// A request id: 32 hex digits, a random per-process prefix and a counter. Request ids must be unique, not
/// unpredictable (clients cannot set them), so this needs no system call per request.
pub(crate) fn request_id() -> HeaderValue {
    static PREFIX: LazyLock<u64> = LazyLock::new(|| {
        getrandom::u64().expect("the operating system's random number generator failed")
    });
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    HeaderValue::from_str(&format!("{:016x}{n:016x}", *PREFIX))
        .expect("hex digits are a valid header value")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tenant(trusted: bool, default_class: SloClass, max_class: SloClass) -> Tenant {
        Tenant {
            name: "agents".into(),
            index: 0,
            max_in_flight: 1,
            trusted,
            allow_class_header: false,
            default_class,
            max_class,
            cache_salt: "salt".into(),
        }
    }

    fn named(name: &str, trusted: bool) -> Tenant {
        Tenant {
            name: name.into(),
            ..tenant(trusted, SloClass::Interactive, SloClass::Interactive)
        }
    }

    fn header(value: &str) -> Option<HeaderValue> {
        Some(HeaderValue::from_str(value).unwrap())
    }

    #[test]
    fn a_session_is_named_by_the_first_source_a_request_has() {
        let trusted = named("agents", true);
        let inputs = |session_id: &str, claude_code: &str| ClientInputs {
            session_id: header(session_id),
            claude_code_session_id: header(claude_code),
            class: None,
        };
        for (inputs, prompt_cache_key, session) in [
            (inputs("voice-RM_a1", "0f3c-b8"), "pck", "voice-RM_a1"),
            (inputs("", "0f3c-b8"), "pck", "0f3c-b8"),
            (inputs("", ""), "pck", "pck"),
            // Not a valid session id: `printf 'agents\0has spaces/and slashes' | shasum -a 256 | cut -c1-32`.
            (
                inputs("", ""),
                "has spaces/and slashes",
                "h-dc629ca91b9da396f87344e8a3e8ecbd",
            ),
        ] {
            let (resolved, named) = resolve_session(&trusted, &inputs, Some(prompt_cache_key));
            assert_eq!((resolved.as_str(), named), (session, true));
        }
        let long = "a".repeat(SessionId::MAX_LEN + 1);
        let (hashed, _) = resolve_session(&trusted, &ClientInputs::default(), Some(&long));
        assert!(hashed.as_str().starts_with("h-"));

        // Without a source, one is minted for this request alone.
        let mint = || resolve_session(&trusted, &ClientInputs::default(), None);
        let (minted, named) = mint();
        assert!(!named && minted.as_str().starts_with("m-") && minted.as_str().len() == 34);
        assert_ne!(minted, mint().0);
    }

    #[test]
    fn an_untrusted_tenant_names_only_sessions_of_its_own() {
        let claude = ClientInputs {
            claude_code_session_id: header("voice-RM_victim"),
            ..ClientInputs::default()
        };
        let resolved = |name, trusted| {
            let (session, _) = resolve_session(&named(name, trusted), &claude, None);
            session.as_str().to_owned()
        };
        assert_eq!(resolved("voice", true), "voice-RM_victim");
        // From an untrusted tenant a valid session id is hashed with the tenant all the same:
        // `printf 'bench\0voice-RM_victim' | shasum -a 256 | cut -c1-32`.
        assert_eq!(
            resolved("bench", false),
            "h-468e550b540d0075ae9e649823e0977e"
        );
        assert_ne!(resolved("other", false), resolved("bench", false));
    }

    #[test]
    fn classes_are_honored_defaulted_and_clamped() {
        use SloClass::*;
        let agents = tenant(true, Background, Interactive);
        assert_eq!(resolve_class(&agents, None).unwrap(), (Background, false));
        assert_eq!(
            resolve_class(&agents, header("interactive").as_ref()).unwrap(),
            (Interactive, false)
        );
        assert_eq!(
            resolve_class(&agents, header("realtime").as_ref()).unwrap(),
            (Interactive, true)
        );
        let err = resolve_class(&agents, header("urgent").as_ref()).unwrap_err();
        assert!(err.to_string().contains("\"urgent\""));
    }

    #[test]
    fn headers_lose_engine_inputs_and_hop_by_hop_fields() {
        let mut headers = HeaderMap::new();
        for (name, value) in [
            ("x-vllm-priority", "-100"),
            ("x-smg-priority", "system"),
            ("x-data-parallel-rank", "1"),
            ("x-session-id", "s-1"),
            ("x-request-id", "theirs"),
            ("x-flatshare-class", "realtime"),
            ("x-flatshare-anything", "1"),
            ("x-claude-code-session-id", "cc-1"),
            ("authorization", "Bearer k"),
            ("x-api-key", "sk-ant-theirs"),
            ("connection", "keep-alive, x-hop"),
            ("x-hop", "1"),
            ("content-length", "10"),
            ("host", "gateway"),
            ("x-keep", "1"),
        ] {
            headers.append(
                HeaderName::from_static(name),
                HeaderValue::from_static(value),
            );
        }
        // A trusted tenant's session and class are consumed, not counted as removed.
        let trusted = Metrics::unregistered();
        let inputs = sanitize_headers(&mut headers.clone(), &named("voice", true), &trusted);
        assert_eq!(inputs.session_id, header("s-1"));
        assert_eq!(inputs.class, header("realtime"));
        assert_eq!(trusted.sanitized_count("x-session-id"), 0);
        assert_eq!(trusted.sanitized_count("x-flatshare-class"), 0);
        assert_eq!(trusted.sanitized_count("x-vllm-priority"), 1);

        let untrusted = Metrics::unregistered();
        let inputs = sanitize_headers(&mut headers, &named("agents", false), &untrusted);
        assert_eq!((inputs.session_id, inputs.class), (None, None));
        assert_eq!(inputs.claude_code_session_id, header("cc-1"));
        assert_eq!(headers.keys().collect::<Vec<_>>(), ["x-keep"]);
        for field in [
            "x-vllm-priority",
            "x-smg-priority",
            "x-data-parallel-rank",
            "x-session-id",
            "x-request-id",
            "x-flatshare-class",
            OTHER_FLATSHARE_HEADER,
        ] {
            assert_eq!(untrusted.sanitized_count(field), 1, "{field}");
        }
    }

    #[test]
    fn the_class_priority_goes_in_the_configured_headers() {
        let session = SessionId::new("s-1").unwrap();
        let id = HeaderValue::from_static("r-1");
        let priorities = |class, signals| {
            let mut headers = HeaderMap::new();
            set_engine_headers(&mut headers, &session, class, &id, signals);
            let value = |name| headers.get(name).map(|v| v.to_str().unwrap().to_owned());
            (value("x-vllm-priority"), value("x-smg-priority"))
        };
        let both = PrioritySignals {
            vllm_header: true,
            smg_header: true,
            ..PrioritySignals::default()
        };
        for (class, vllm, smg) in [
            (SloClass::Realtime, "0", "system"),
            (SloClass::Interactive, "1", "interactive"),
            (SloClass::Background, "2", "bulk"),
        ] {
            assert_eq!(
                priorities(class, both),
                (Some(vllm.into()), Some(smg.into()))
            );
            assert_eq!(priorities(class, PrioritySignals::default()), (None, None));
        }
    }

    #[test]
    fn hex_is_lowercase_and_ids_differ() {
        assert_eq!(hex(&[0x00, 0x9f, 0xff]), "009fff");
        assert_ne!(random_hex(), random_hex());
        let (a, b) = (request_id(), request_id());
        assert_eq!(a.len(), 32);
        assert_eq!(
            a.as_bytes()[..16],
            b.as_bytes()[..16],
            "one prefix per process"
        );
        assert_ne!(a, b);
    }
}
