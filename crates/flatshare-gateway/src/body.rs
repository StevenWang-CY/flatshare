//! A request's body: read within the gateway's bounds, and rewritten for the engine. The rewrite removes the fields
//! only the gateway may set, sets the tenant's `cache_salt`, and bounds the reply ([`crate::bounds`]).

use std::fmt;
use std::io::Write as _;
use std::time::Instant;

use axum::body::Body;
use bytes::{Bytes, BytesMut};
use flatshare_proto::headers::ENGINE_CONTROL_BODY_FIELDS;
use http::StatusCode;
use http_body::Body as _;
use http_body_util::BodyExt;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::value::RawValue;

use crate::answer::Answer;
use crate::bounds::{self, Bounds};
use crate::deadline::Timeout;
use crate::intake::BodyBytes;
use crate::metrics::Metrics;

/// Why a body was not read.
#[derive(Debug)]
pub(crate) enum Unread {
    /// It is too large (413) or unreadable (400).
    Invalid(Answer),
    /// The gateway's budget for the bodies it holds cannot take it.
    NoBudget,
    /// Its deadline passed.
    Late(Timeout),
}

/// Reads a body of at most `limit` bytes by `deadline`. Its bytes come from the gateway's `budget`: a declared length
/// at once, before anything is read, and the rest as it arrives.
pub(crate) async fn read(
    mut body: Body,
    limit: usize,
    budget: &mut BodyBytes,
    (deadline, timeout): (Instant, Timeout),
) -> Result<Bytes, Unread> {
    let too_large = || {
        let message = format!("the request body exceeds {limit} bytes");
        Unread::Invalid(Answer::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "body_too_large",
            message,
        ))
    };
    let declared = usize::try_from(body.size_hint().lower()).unwrap_or(usize::MAX);
    if declared > limit {
        return Err(too_large());
    }
    budget.take(declared).map_err(|_| Unread::NoBudget)?;
    let mut read = BytesMut::with_capacity(declared);
    loop {
        let frame = match tokio::time::timeout_at(deadline.into(), body.frame()).await {
            Ok(Some(frame)) => frame,
            Ok(None) => return Ok(read.freeze()),
            Err(_) => return Err(Unread::Late(timeout)),
        };
        let frame = frame.map_err(|err| {
            let message = format!("cannot read the request body: {err}");
            Unread::Invalid(Answer::new(
                StatusCode::BAD_REQUEST,
                "unreadable_body",
                message,
            ))
        })?;
        let Ok(data) = frame.into_data() else {
            continue;
        };
        let total = read.len() + data.len();
        if total > limit {
            return Err(too_large());
        }
        let more = total.saturating_sub(budget.taken());
        budget.take(more).map_err(|_| Unread::NoBudget)?;
        read.extend_from_slice(&data);
    }
}

/// A rewritten body.
#[derive(Debug)]
pub(crate) struct Rewritten {
    pub json: Bytes,
    /// One of the sources of the request's session.
    pub prompt_cache_key: Option<String>,
}

/// Rewrites a body: without the engine-control fields, with the tenant's `cache_salt`, with the class's `priority` if
/// the engine reads it there, and with the reply capped at its class's cap. Its reply limits and choices are checked.
///
/// Only the top level is parsed, and its values are copied as they are, so the cost is one validating scan and one copy
/// whatever the body's size. A key spelled with an escape is the key it spells, as the engine reads it.
pub(crate) fn rewrite(
    body: &[u8],
    cache_salt: &str,
    priority: Option<i32>,
    bounds: Bounds,
    metrics: &Metrics,
) -> Result<Rewritten, Answer> {
    let Members(members) = serde_json::from_slice(body).map_err(|err| {
        let message = format!("the request body must be a JSON object: {err}");
        Answer::new(StatusCode::BAD_REQUEST, "invalid_json", message)
    })?;
    let asked = bounds::read(&members, bounds.max_choices)?;
    let mut json = Vec::with_capacity(body.len() + 64);
    let mut prompt_cache_key = None;
    json.push(b'{');
    if let Some(cap) = bounds.cap {
        asked.write_capped(&mut json, bounds.route, cap);
    }
    for (key, value) in &members {
        let mut control = ENGINE_CONTROL_BODY_FIELDS.into_iter();
        if let Some(field) = control.find(|field| field == key) {
            metrics.sanitized(field);
            continue;
        }
        if bounds.cap.is_some() && bounds::is_reply_limit(key) {
            continue;
        }
        if key == "prompt_cache_key" {
            prompt_cache_key = serde_json::from_str(value.get()).ok();
        }
        write_member(&mut json, key, value);
    }
    if let Some(priority) = priority {
        write!(json, "\"priority\":{priority},").expect("writing to a Vec cannot fail");
    }
    json.extend_from_slice(b"\"cache_salt\":");
    serde_json::to_writer(&mut json, cache_salt).expect("writing to a Vec cannot fail");
    json.push(b'}');
    Ok(Rewritten {
        json: json.into(),
        prompt_cache_key,
    })
}

/// Caps the reply of a rewritten body at `cap` tokens, over its class's cap: the lower of the two holds.
pub(crate) fn cap_reply(body: &[u8], bounds: Bounds, cap: u32) -> Bytes {
    let Members(members) = serde_json::from_slice(body).expect("a rewritten body is an object");
    let asked = bounds::read(&members, bounds.max_choices).expect("the rewrite checked it");
    let mut json = Vec::with_capacity(body.len() + 32);
    json.push(b'{');
    asked.write_capped(&mut json, bounds.route, cap);
    for (key, value) in &members {
        if !bounds::is_reply_limit(key) {
            write_member(&mut json, key, value);
        }
    }
    // Every member ends with a comma, and a rewritten body has its cache salt among them.
    *json.last_mut().expect("a member was written") = b'}';
    json.into()
}

fn write_member(json: &mut Vec<u8>, key: &str, value: &RawValue) {
    serde_json::to_writer(&mut *json, key).expect("writing to a Vec cannot fail");
    json.push(b':');
    json.extend_from_slice(value.get().as_bytes());
    json.push(b',');
}

/// The top-level members of a JSON object, in order and duplicates kept, with raw values.
struct Members<'a>(Vec<(String, &'a RawValue)>);

impl<'de> serde::Deserialize<'de> for Members<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Object;
        impl<'de> Visitor<'de> for Object {
            type Value = Members<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut members = Vec::with_capacity(map.size_hint().unwrap_or(16));
                while let Some(member) = map.next_entry()? {
                    members.push(member);
                }
                Ok(Members(members))
            }
        }
        deserializer.deserialize_map(Object)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::types::Route;

    const ROUTES: [Route; 4] = [
        Route::ChatCompletions,
        Route::Completions,
        Route::Responses,
        Route::Messages,
    ];

    /// The bounds of a request of `route`, at one choice, whose class caps its reply at `cap`.
    fn bounds(route: Route, cap: Option<u32>) -> Bounds {
        Bounds {
            route,
            cap,
            max_choices: 1,
        }
    }

    fn rewritten(body: &str, bounds: Bounds) -> Bytes {
        let out = rewrite(body.as_bytes(), "s", None, bounds, &Metrics::unregistered());
        out.unwrap().json
    }

    #[test]
    fn a_body_loses_the_engines_fields_and_gains_the_salt() {
        let metrics = Metrics::unregistered();
        let body = br#"{"model":"m","pri\u006frity":-9,"messages":[{"role":"user","content":"hi \"priority\""}],
            "session_id":"x","kv_transfer_params":{"a":1},"ec_transfer_params":{"b":2},"cache_salt":"theirs",
            "request_id":"r",
            "vllm_xargs":{"session_id":"y"},"rid":"theirs","extra_key":"other-tenant",
            "session_params":{"id":"s"},"custom_labels":{"x":"y"},"routed_dp_rank":1,"data_parallel_rank":1,
            "disagg_prefill_dp_rank":0,"bootstrap_host":"h","bootstrap_port":1,"bootstrap_room":7,
            "prompt_cache_key":"pck-1","stream":true}"#;
        let chat = bounds(Route::ChatCompletions, None);
        let out = rewrite(body, "0123", None, chat, &metrics).unwrap();
        let value: Value = serde_json::from_slice(&out.json).unwrap();
        assert_eq!(
            value,
            json!({"model": "m", "messages": [{"role": "user", "content": "hi \"priority\""}],
                   "prompt_cache_key": "pck-1", "stream": true, "cache_salt": "0123"})
        );
        assert_eq!(out.prompt_cache_key.as_deref(), Some("pck-1"));
        for field in ENGINE_CONTROL_BODY_FIELDS {
            assert_eq!(metrics.sanitized_count(field), 1, "{field}");
        }
        // For an engine that reads the priority from the body, the gateway's replaces the client's.
        let out = rewrite(body, "0123", Some(2), chat, &metrics).unwrap();
        let value: Value = serde_json::from_slice(&out.json).unwrap();
        assert_eq!(value["priority"], 2);
    }

    #[test]
    fn a_body_must_be_a_json_object() {
        let metrics = Metrics::unregistered();
        let chat = bounds(Route::ChatCompletions, None);
        for body in ["", "[1]", "\"s\"", "{\"a\":", "{} {}", "{\"a\":1,}"] {
            let refused = rewrite(body.as_bytes(), "s", None, chat, &metrics).unwrap_err();
            assert_eq!(refused.code, "invalid_json", "{body:?}");
        }
        for (body, priority, out) in [
            (" { } ", None, r#"{"cache_salt":"s"}"#),
            ("{}", Some(0), r#"{"priority":0,"cache_salt":"s"}"#),
        ] {
            let rewritten = rewrite(body.as_bytes(), "s", priority, chat, &metrics).unwrap();
            assert_eq!(rewritten.json, out);
        }
    }

    #[test]
    fn a_capped_body_gets_its_routes_own_limits_at_the_lower_of_the_two() {
        use Route::*;
        // Every arrangement of limits is a case of the reply-caps fixture; these are the rules.
        let limits = |route, limit: u64| match route {
            ChatCompletions => json!({"max_completion_tokens": limit, "max_tokens": limit}),
            Responses => json!({"max_output_tokens": limit}),
            _ => json!({"max_tokens": limit}),
        };
        for (route, body, limit) in [
            // Chat Completions: the first of its two limits that is not null. It ignores max_output_tokens.
            (ChatCompletions, r#"{}"#, 24),
            (ChatCompletions, r#"{"max_output_tokens":5}"#, 24),
            (ChatCompletions, r#"{"max_tokens":200}"#, 24),
            (ChatCompletions, r#"{"max_tokens":0}"#, 0),
            (
                ChatCompletions,
                r#"{"max_completion_tokens":200,"max_tokens":3}"#,
                24,
            ),
            (
                ChatCompletions,
                r#"{"max_completion_tokens":null,"max_tokens":9}"#,
                9,
            ),
            // Completions: vLLM's 16 for a body without a limit, and none for a null one.
            (Completions, r#"{}"#, 16),
            (Completions, r#"{"max_tokens":null}"#, 24),
            (Completions, r#"{"max_completion_tokens":2}"#, 16),
            (Responses, r#"{"max_output_tokens":7}"#, 7),
            (Responses, r#"{"max_tokens":7}"#, 24),
            (Messages, r#"{"max_tokens":32000}"#, 24),
        ] {
            let mut expected = limits(route, limit);
            expected["cache_salt"] = "s".into();
            let out = rewritten(body, bounds(route, Some(24)));
            let out: Value = serde_json::from_slice(&out).unwrap();
            assert_eq!(out, expected, "{route:?} {body}");
        }
        // The limits come first, and every other value is copied as it is.
        let body =
            r#"{"messages":[{"role":"user","content":"\"max_tokens\":1"}],"max_tokens":99,"n":1}"#;
        assert_eq!(
            rewritten(body, bounds(ChatCompletions, Some(24))),
            r#"{"max_completion_tokens":24,"max_tokens":24,"messages":[{"role":"user","content":"\"max_tokens\":1"}],"n":1,"cache_salt":"s"}"#
        );
        // Without a cap, the limits stay as they are.
        let body = r#"{"max_output_tokens":4000,"max_tokens":null,"max_completion_tokens":7}"#;
        for route in ROUTES {
            assert_eq!(
                rewritten(body, bounds(route, None)),
                r#"{"max_output_tokens":4000,"max_tokens":null,"max_completion_tokens":7,"cache_salt":"s"}"#
            );
        }
    }

    #[test]
    fn two_caps_make_the_body_that_the_lower_one_would() {
        for body in [
            r#"{"model":"m","messages":[{"role":"user","content":"\"max_tokens\":1"}]}"#,
            r#"{"model":"m","max_tokens":100,"max_completion_tokens":12}"#,
            r#"{"max_tokens":null,"prompt":"p","priority":3}"#,
            r#"{"max_output_tokens":4000,"input":"p","cache_salt":"theirs"}"#,
            r#"{"max_completion_tokens":null,"max_tokens":7}"#,
            r#"{}"#,
            r#"{"max_completion_tokens":0}"#,
        ] {
            for route in ROUTES {
                let plain = rewritten(body, bounds(route, None));
                for cap in [1, 16, 24, 4096] {
                    let once = bounds(route, Some(cap));
                    let capped = rewritten(body, once);
                    let case = format!("{body} {route:?} {cap}");
                    assert_eq!(capped, cap_reply(&plain, once, cap), "{case}");
                    for lower in [1, 16, 64] {
                        let twice = cap_reply(&capped, once, lower);
                        let lowest = rewritten(body, bounds(route, Some(cap.min(lower))));
                        assert_eq!(twice, lowest, "{case} {lower}");
                    }
                }
            }
        }
    }
}
