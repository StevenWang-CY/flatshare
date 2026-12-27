//! What a request becomes on its way to the engine: who sent it, its class and session, its sanitized headers and
//! body, its reply caps, and the refusals before anything goes upstream.

use http::StatusCode;
use serde_json::json;

use crate::common::*;

#[tokio::test]
async fn engine_inputs_from_clients_are_replaced_by_the_gateways() {
    let mock = Mock::start(Script::Json(r#"{"id":"c-1","choices":[]}"#)).await;
    let gw = Gateway::start(&mock, "").await;
    let body = r#"{"model":"qwen","messages":[],"priority":-100,"session_id":"s","kv_transfer_params":{"a":1},
        "cache_salt":"theirs","request_id":"r-1","vllm_xargs":{"session_id":"s"},"prompt_cache_key":"bench-7"}"#;
    let headers = [
        BENCH_AUTH,
        ("x-vllm-priority", "-100"),
        ("x-smg-priority", "system"),
        ("x-session-id", "someone-else"),
        ("x-data-parallel-rank", "3"),
        ("x-request-id", "theirs"),
        ("x-flatshare-class", "realtime"),
        ("x-flatshare-anything", "1"),
        ("connection", "x-hop"),
        ("x-hop", "1"),
        ("x-trace", "kept"),
    ];
    let reply = post(&gw.tcp, COMPLETIONS, &headers, body).await;
    assert_eq!(reply.status, 200);
    assert_eq!(&reply.body[..], br#"{"id":"c-1","choices":[]}"#);

    let seen = mock.last();
    let request_id = reply.header("x-request-id").unwrap();
    assert!(request_id.len() == 32 && request_id != "theirs");
    // An untrusted tenant's X-Session-ID and X-Flatshare-Class are ignored: the session comes from prompt_cache_key,
    // hashed with the tenant (`printf 'bench\0bench-7' | shasum -a 256 | cut -c1-32`), and the class is the
    // tenant's default, interactive.
    let session = "h-17636c9ec78323ab9bd295ae7d8a40c1";
    assert_eq!(reply.header("x-flatshare-session-id"), Some(session));
    for (name, sent) in [
        ("x-request-id", Some(request_id)),
        ("x-session-id", Some(session)),
        ("x-vllm-priority", Some("1")),
        ("content-type", Some("application/json")),
        ("x-trace", Some("kept")),
        ("authorization", None),
        ("x-smg-priority", None),
        ("x-data-parallel-rank", None),
        ("x-flatshare-class", None),
        ("x-flatshare-anything", None),
        ("x-hop", None),
    ] {
        assert_eq!(seen.header(name), sent, "{name}");
    }
    assert_eq!(
        seen.json(),
        json!({"model": "qwen", "messages": [], "prompt_cache_key": "bench-7", "cache_salt": BENCH_SALT})
    );
    let metrics = gw.metrics().await;
    for field in [
        "x-vllm-priority",
        "x-smg-priority",
        "x-session-id",
        "x-data-parallel-rank",
        "x-request-id",
        "x-flatshare-class",
        "x-flatshare-*",
        "priority",
        "session_id",
        "kv_transfer_params",
        "cache_salt",
        "request_id",
        "vllm_xargs",
    ] {
        let series = format!("flatshare_gateway_sanitized_total{{field=\"{field}\"}}");
        assert_metrics(&metrics, &[(&series, 1.0)]);
    }
}

/// SGLang reads its request id, cache namespace, session and routing from fields of its own, and vLLM the encoder
/// cache's connector: none is the client's. `background` and `store` of the Responses API pass.
#[tokio::test]
async fn the_fields_other_engines_and_connectors_read_are_removed_as_well() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "upstream_priority = [\"body\"]").await;
    for (path, body, sent) in [
        (
            COMPLETIONS,
            r#"{"model":"qwen","messages":[],"rid":"someone-elses-id","extra_key":"other-tenant",
                "session_params":{"id":"s"},"custom_labels":{"x":"y"},"routed_dp_rank":1,"data_parallel_rank":1,
                "disagg_prefill_dp_rank":0,"bootstrap_host":"h","bootstrap_port":1,"bootstrap_room":7,
                "priority":-100}"#,
            json!({"model": "qwen", "messages": [], "priority": 1, "cache_salt": BENCH_SALT}),
        ),
        (
            "/v1/responses",
            r#"{"model":"qwen","input":"hi","background":true,"store":false,
                "ec_transfer_params":{"peer_host":"10.0.0.9","peer_port":1}}"#,
            json!({"model": "qwen", "input": "hi", "background": true, "store": false, "priority": 1,
                "cache_salt": BENCH_SALT}),
        ),
    ] {
        let reply = post(&gw.tcp, path, &[BENCH_AUTH], body).await;
        assert_eq!(reply.status, 200);
        assert_eq!(mock.last().json(), sent);
    }
    gw.assert_metrics(&[(
        "flatshare_gateway_sanitized_total{field=\"ec_transfer_params\"}",
        1.0,
    )])
    .await;
}

#[tokio::test]
async fn trusted_tenants_choose_session_and_class_within_their_limits() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "").await;
    // The session and the priority a request goes up with.
    let send = async |target: &Target, headers: &[(&str, &str)], body: &str| {
        let reply = post(target, COMPLETIONS, headers, body).await;
        assert_eq!(reply.status, 200, "{:?}", reply.body);
        let seen = mock.last();
        let session = seen.header("x-session-id").unwrap();
        assert_eq!(reply.header("x-flatshare-session-id"), Some(session));
        let priority = seen.header("x-vllm-priority").unwrap();
        (session.to_owned(), priority.to_owned())
    };

    // The default class, background, and a minted session.
    let (session, priority) = send(&gw.tcp, &[AGENTS_AUTH], CHAT).await;
    assert!(
        session.starts_with("m-") && session.len() == 34,
        "{session}"
    );
    assert_eq!(priority, "2");
    assert_eq!(mock.last().json()["cache_salt"], AGENTS_SALT);
    // X-Flatshare-Class is honored up to max_class (interactive); realtime is clamped and counted.
    for class in ["interactive", "realtime"] {
        let headers = [AGENTS_AUTH, ("x-flatshare-class", class)];
        assert_eq!(send(&gw.tcp, &headers, CHAT).await.1, "1", "{class}");
    }
    gw.await_metric("flatshare_gateway_class_clamped_total", 1.0)
        .await;

    // Session sources in order: X-Session-ID, X-Claude-Code-Session-ID, prompt_cache_key. One that is not a session
    // id is hashed with the tenant: sha256("agents", NUL, "has space").
    let keyed = r#"{"model":"qwen","prompt_cache_key":"pck-1"}"#;
    let named = ("x-session-id", "agent-42");
    let claude = (
        "x-claude-code-session-id",
        "0f3c2a9e-5b1d-4c8e-9a77-2d6f1e0b8c41",
    );
    let spaced = ("x-session-id", "has space");
    let hashed = "h-e19e109c9994ca8a87bf597385621785";
    for (headers, session) in [
        (&[AGENTS_AUTH, named, claude][..], "agent-42"),
        (&[AGENTS_AUTH, claude], claude.1),
        (&[AGENTS_AUTH], "pck-1"),
        (&[AGENTS_AUTH, spaced], hashed),
    ] {
        assert_eq!(send(&gw.tcp, headers, keyed).await.0, session);
    }

    // The voice tenant needs no key on its Unix socket and may use realtime: priority 0.
    let voice = send(&gw.unix, &[("x-session-id", "voice-RM_a1B2c3")], CHAT).await;
    assert_eq!(voice, ("voice-RM_a1B2c3".into(), "0".into()));
    assert_eq!(mock.last().json()["cache_salt"], VOICE_SALT);
}

#[tokio::test]
async fn an_agent_can_change_class_without_session_or_event_authority() {
    let mock = Mock::start(Script::Json("{}")).await;
    let editor = format!(
        "[tenants.editor]\nkeys_sha256 = [\"{}\"]\nallow_class_header = true\ndefault_class = \"background\"\n\
         max_class = \"interactive\"",
        key_digest("editor-key")
    );
    let gw = Gateway::start(&mock, &editor).await;
    let auth = ("authorization", "Bearer editor-key");
    let body = r#"{"model":"qwen","messages":[],"priority":0,"prompt_cache_key":"edit"}"#;
    let mut identities = Vec::new();
    for (class, priority) in [
        (None, "2"),
        (Some("background"), "2"),
        (Some("interactive"), "1"),
        (Some("realtime"), "1"),
    ] {
        let mut headers = vec![auth, ("x-session-id", "foreign")];
        headers.extend(class.map(|class| ("x-flatshare-class", class)));
        assert_eq!(post(&gw.tcp, COMPLETIONS, &headers, body).await.status, 200);
        let seen = mock.last();
        assert_eq!(seen.header("x-vllm-priority"), Some(priority));
        assert_eq!(seen.header("x-flatshare-class"), None);
        let session = seen.header("x-session-id").unwrap().to_owned();
        assert!(session.starts_with("h-"), "{session}");
        identities.push((session, seen.json()["cache_salt"].clone()));
    }
    identities.dedup();
    assert_eq!(
        identities.len(),
        1,
        "one session, one cache: {identities:?}"
    );
    let reply = post(&gw.tcp, "/v1/events", &[auth], "{}").await;
    assert_eq!(reply.status, 403);
}

#[tokio::test]
async fn the_class_priority_goes_upstream_in_each_configured_signal() {
    let mock = Mock::start(Script::Json("{}")).await;
    // The client's own priorities never reach the upstream.
    let theirs = [("x-vllm-priority", "-9"), ("x-smg-priority", "system")];
    let body = r#"{"model":"qwen","priority":-9}"#;
    // Each configuration with whether it sends X-Vllm-Priority, X-SMG-Priority and the body's priority.
    for (top, [vllm, smg, in_body]) in [
        ("", [true, false, false]),
        ("upstream_priority = []", [false, false, false]),
        ("upstream_priority = [\"smg-header\"]", [false, true, false]),
        ("upstream_priority = [\"body\"]", [false, false, true]),
        (
            "upstream_priority = [\"vllm-header\", \"smg-header\", \"body\"]",
            [true, true, true],
        ),
    ] {
        let gw = Gateway::start(&mock, top).await;
        for (target, auth, priority, class) in [
            (&gw.unix, None, "0", "system"),
            (&gw.tcp, Some(BENCH_AUTH), "1", "interactive"),
            (&gw.tcp, Some(AGENTS_AUTH), "2", "bulk"),
        ] {
            let headers: Vec<_> = theirs.into_iter().chain(auth).collect();
            assert_eq!(post(target, COMPLETIONS, &headers, body).await.status, 200);
            let seen = mock.last();
            let sent = (
                seen.header("x-vllm-priority"),
                seen.header("x-smg-priority"),
                seen.json().get("priority").map(ToString::to_string),
            );
            let expected = (
                vllm.then_some(priority),
                smg.then_some(class),
                in_body.then(|| priority.to_owned()),
            );
            assert_eq!(sent, expected, "{top:?}");
        }
    }
}

#[tokio::test]
async fn requests_without_a_known_key_get_401_except_on_the_tenant_socket() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "").await;
    for headers in [
        &[][..],
        &[("authorization", "Bearer agents-key2")],
        &[("authorization", "Basic YWdlbnRzLWtleQ==")],
    ] {
        for path in [
            COMPLETIONS,
            "/v1/responses",
            "/v1/messages",
            "/v1/messages/count_tokens",
        ] {
            let reply = post(&gw.tcp, path, headers, CHAT).await;
            assert_eq!(reply.status, 401, "{path} {headers:?}");
            assert_eq!(
                reply.json(),
                json!({"error": {"message": "missing or unknown API key", "type": "authentication_error",
                                 "code": "invalid_api_key"}})
            );
            assert!(reply.header("x-request-id").is_some());
        }
        let models = get(&gw.tcp, "/v1/models", headers).await;
        assert_eq!(models.status, 401);
    }
    assert!(mock.requests().is_empty());
    // The voice worker's OpenAI client sends a placeholder key; on the voice socket that is still voice.
    let placeholder = ("authorization", "Bearer local");
    let reply = post(&gw.unix, "/v1/responses", &[placeholder], CHAT).await;
    assert_eq!(reply.status, 200);
    assert_eq!(mock.last().path, "/v1/responses");
    assert_eq!(mock.last().header("x-vllm-priority"), Some("0"));
}

#[tokio::test]
async fn a_request_the_gateway_cannot_read_never_goes_upstream() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "max_body_bytes = 1024").await;
    let large = format!(r#"{{"model":"{}"}}"#, "x".repeat(2000));
    for framing in [None, Some(("transfer-encoding", "chunked"))] {
        let headers: Vec<_> = [AGENTS_AUTH].into_iter().chain(framing).collect();
        let reply = post(&gw.tcp, COMPLETIONS, &headers, &large).await;
        reply.error(413, "body_too_large");
    }
    for body in ["{not json", "[1, 2]", ""] {
        let reply = post(&gw.tcp, COMPLETIONS, &[AGENTS_AUTH], body).await;
        reply.error(400, "invalid_json");
    }
    let urgent = [AGENTS_AUTH, ("x-flatshare-class", "urgent")];
    let reply = post(&gw.tcp, "/v1/completions", &urgent, CHAT).await;
    assert!(reply.error(400, "invalid_class").contains("urgent"));
    assert_eq!(reply.json()["error"]["type"], "invalid_request_error");
    assert!(mock.requests().is_empty());
}

/// Each class's cap, written in the fields its route's engine reads and in no other: `reply-caps.json` holds the rule
/// for every combination.
#[tokio::test]
async fn a_classs_reply_cap_is_written_in_its_routes_own_fields() {
    let mock = Mock::start(Script::Json("{}")).await;
    let top =
        "[classes.realtime]\nmax_reply_tokens = 24\n[classes.background]\nmax_reply_tokens = 100";
    let gw = Gateway::start(&mock, top).await;
    let (voice, agents, bench) = (
        (&gw.unix, None),
        (&gw.tcp, Some(AGENTS_AUTH)),
        (&gw.tcp, Some(BENCH_AUTH)),
    );
    let (completions, responses, messages) = ("/v1/completions", "/v1/responses", "/v1/messages");
    for ((target, auth), path, asked, sent) in [
        // Chat Completions: both of its fields, whichever the client set. One the engine ignores is no way around.
        (voice, COMPLETIONS, r#""max_tokens":200"#, [24, 24, 0]),
        (voice, COMPLETIONS, r#""max_tokens":8"#, [8, 8, 0]),
        (voice, COMPLETIONS, r#""n":1"#, [24, 24, 0]),
        (voice, COMPLETIONS, r#""max_output_tokens":5"#, [24, 24, 0]),
        (
            voice,
            COMPLETIONS,
            r#""max_completion_tokens":null,"max_tokens":12"#,
            [12, 12, 0],
        ),
        // Completions: max_tokens alone, 16 without one, as vLLM's default.
        (agents, completions, r#""prompt":"p""#, [16, 0, 0]),
        (
            agents,
            completions,
            r#""max_completion_tokens":5000"#,
            [16, 0, 0],
        ),
        (agents, completions, r#""max_tokens":null"#, [100, 0, 0]),
        // The Responses API: max_output_tokens alone.
        (agents, responses, r#""max_tokens":10"#, [0, 0, 100]),
        (agents, responses, r#""max_output_tokens":30"#, [0, 0, 30]),
        // The Messages API: max_tokens alone.
        (voice, messages, r#""max_tokens":200"#, [24, 0, 0]),
        (voice, messages, r#""max_tokens":8"#, [8, 0, 0]),
        (voice, messages, r#""n":1"#, [24, 0, 0]),
        (
            voice,
            messages,
            r#""max_tokens":12,"max_completion_tokens":4000"#,
            [12, 0, 0],
        ),
        // The interactive class has no cap, and its limits pass as they are.
        (
            bench,
            COMPLETIONS,
            r#""max_tokens":200,"max_output_tokens":5"#,
            [200, 0, 5],
        ),
        (bench, completions, r#""prompt":"p""#, [0, 0, 0]),
        (bench, messages, r#""max_tokens":200"#, [200, 0, 0]),
    ] {
        let headers: Vec<_> = auth.into_iter().collect();
        let asked =
            format!(r#"{{"model":"qwen","messages":[{{"role":"user","content":"hi"}}],{asked}}}"#);
        let reply = post(target, path, &headers, &asked).await;
        assert_eq!(reply.status, 200, "{path} {asked}");
        let body = mock.last().json();
        let limit = |field| body.get(field).map_or(0, |limit| limit.as_u64().unwrap());
        let limits = ["max_tokens", "max_completion_tokens", "max_output_tokens"].map(limit);
        assert_eq!(limits, sent, "{path} {asked}: {body}");
        assert_eq!(body["messages"][0]["content"], "hi");
    }
    // Without a policy there is no degrade to count it as.
    let degraded = "flatshare_gateway_admission_degraded_total";
    assert_eq!(metric(&gw.metrics().await, degraded), None);
}

#[tokio::test]
async fn limits_and_choices_the_engine_could_read_otherwise_are_400() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "[classes.realtime]\nmax_reply_tokens = 24").await;
    for (path, asked, code, param) in [
        (COMPLETIONS, r#""n":8"#, "too_many_choices", "n"),
        (COMPLETIONS, r#""best_of":2"#, "too_many_choices", "best_of"),
        (COMPLETIONS, r#""n":0"#, "invalid_choices", "n"),
        // Python's json keeps the last of a key given twice.
        (
            COMPLETIONS,
            r#""max_tokens":8,"max_tokens":9000"#,
            "duplicate_field",
            "max_tokens",
        ),
        (
            "/v1/messages",
            r#""max_tokens":1,"max_tokens":9000"#,
            "duplicate_field",
            "max_tokens",
        ),
        (
            COMPLETIONS,
            r#""max_tokens":"9000""#,
            "invalid_reply_limit",
            "max_tokens",
        ),
        (
            COMPLETIONS,
            r#""max_completion_tokens":-5"#,
            "invalid_reply_limit",
            "max_completion_tokens",
        ),
    ] {
        let asked = format!(r#"{{"messages":[],{asked}}}"#);
        for (target, headers) in [(&gw.unix, &[][..]), (&gw.tcp, &[AGENTS_AUTH])] {
            let reply = post(target, path, headers, &asked).await;
            reply.error(400, code);
            let error = &reply.json()["error"];
            assert_eq!(
                (&error["type"], &error["param"]),
                (&json!("invalid_request_error"), &json!(param))
            );
        }
    }
    assert!(mock.requests().is_empty(), "none reached the engine");
    // A deployment may allow more than one choice.
    let more = Gateway::start(&mock, "max_choices = 4").await;
    let four = r#"{"messages":[],"n":4}"#;
    assert_eq!(post(&more.unix, COMPLETIONS, &[], four).await.status, 200);
}

/// `/v1/messages` and its `count_tokens`, as Claude Code sends them, have the tenants, classes, sessions and
/// sanitization of Chat Completions.
#[tokio::test]
async fn the_messages_api_is_under_chats_contract() {
    let mock = Mock::start(Script::Json(r#"{"input_tokens":7}"#)).await;
    let gw = Gateway::start(&mock, "[classes.interactive]\nmax_reply_tokens = 24").await;
    let claude = ("x-claude-code-session-id", "cc-session-1");
    assert_eq!(chat(&gw.tcp, &[BENCH_AUTH, claude]).await.status, 200);
    let session = mock.last().header("x-session-id").unwrap().to_owned();

    let body = r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"priority":-100,
        "kv_transfer_params":{"a":1},"ec_transfer_params":{"b":2},"cache_salt":"theirs","vllm_xargs":{"session_id":"s"}}"#;
    let sent = json!({"model": "qwen", "messages": [{"role": "user", "content": "hi"}], "cache_salt": BENCH_SALT});
    let mut capped = sent.clone();
    capped["max_tokens"] = json!(24);
    // Counting generates nothing, so the cap writes no limit.
    for (path, sent) in [
        ("/v1/messages", capped),
        ("/v1/messages/count_tokens", sent),
    ] {
        let headers = [
            BENCH_AUTH,
            ("x-vllm-priority", "-100"),
            ("x-flatshare-class", "realtime"),
            claude,
        ];
        let reply = post(&gw.tcp, path, &headers, body).await;
        assert_eq!(
            (reply.status, reply.text()),
            (StatusCode::OK, r#"{"input_tokens":7}"#.into())
        );
        assert_eq!(reply.header("x-flatshare-session-id"), Some(&session[..]));
        let seen = mock.last();
        assert_eq!(seen.path, path);
        assert_eq!(seen.json(), sent);
        assert_eq!(seen.header("x-session-id"), Some(&session[..]));
        // An untrusted tenant's class header is ignored: its default, interactive, is priority 1.
        assert_eq!(seen.header("x-vllm-priority"), Some("1"));
        assert_eq!(seen.header("x-flatshare-class"), None);
        let answered = format!(
            "flatshare_gateway_requests_total{{tenant=\"bench\",route=\"{path}\",class=\"interactive\",\
             status=\"200\"}}"
        );
        gw.await_metric(&answered, 1.0).await;
    }
    // A trusted tenant chooses its class within its bound.
    for (headers, priority) in [
        (&[AGENTS_AUTH, INTERACTIVE][..], "1"),
        (&[AGENTS_AUTH], "2"),
    ] {
        assert_eq!(
            post(&gw.tcp, "/v1/messages", headers, CHAT).await.status,
            200
        );
        assert_eq!(mock.last().header("x-vllm-priority"), Some(priority));
    }
}

#[tokio::test]
async fn models_pass_through_and_other_routes_are_openai_errors() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "").await;
    let reply = get(&gw.tcp, "/v1/models", &[BENCH_AUTH]).await;
    assert_eq!(reply.status, 200);
    assert_eq!(reply.json()["data"][0]["id"], "qwen");
    let seen = mock.last();
    assert_eq!(seen.path, "/v1/models");
    assert_eq!(seen.header("x-request-id"), reply.header("x-request-id"));
    assert_eq!(seen.header("authorization"), None);

    // The errors name what was asked for.
    let unknown = post(&gw.tcp, "/v1/embeddings", &[BENCH_AUTH], CHAT).await;
    assert_eq!(
        unknown.error(404, "not_found"),
        "no such route: POST /v1/embeddings"
    );
    let method = get(&gw.tcp, COMPLETIONS, &[BENCH_AUTH]).await;
    assert_eq!(
        method.error(405, "method_not_allowed"),
        "the route does not accept this method: GET /v1/chat/completions"
    );
}

#[tokio::test]
async fn health_answers_and_ready_follows_the_upstream() {
    let mock = Mock::start(Script::Json("{}")).await;
    for (healthy, ready) in [(true, 200), (false, 503)] {
        mock.set_healthy(healthy);
        let gw = Gateway::start(&mock, "").await;
        let health = get(&gw.tcp, "/health", &[]).await;
        assert_eq!(
            (health.status, health.text()),
            (StatusCode::OK, "ok\n".into())
        );
        assert_eq!(get(&gw.tcp, "/ready", &[]).await.status, ready);
    }
}
