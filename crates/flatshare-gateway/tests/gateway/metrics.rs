//! `/metrics` and `/metrics/engine`: who may read them, and the series each policy exports.

use std::os::unix::fs::MetadataExt;

use crate::common::*;

#[tokio::test]
async fn only_the_private_socket_can_pair_the_agent_with_a_local_engine() {
    let mock = Mock::start_unix(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "[classes.interactive]\nmax_reply_tokens = 6400").await;
    let Target::Tcp(tcp) = gw.tcp else {
        unreachable!()
    };
    let path = "/ready?local";
    assert_eq!(get(&gw.unix, "/ready", &[]).await.text(), "ready\n");
    assert_eq!(get(&gw.tcp, path, &[BENCH_AUTH]).await.text(), "ready\n");
    assert_eq!(get(&gw.unix, path, &[]).await.status, 409);
    let actual = get(&gw.unix, path, &[BENCH_AUTH]).await;
    assert_eq!(actual.status, 200);
    let details = actual.json();
    let file = std::fs::metadata(mock.upstream.strip_prefix("unix:").unwrap()).unwrap();
    let instance = details["instance"].as_str().unwrap();
    assert_eq!(instance.len(), 32);
    assert_eq!(
        details,
        serde_json::json!({
            "pid": std::process::id(),
            "engine_pid": std::process::id(),
            "socket_id": [file.dev(), file.ino()],
            "instance": instance,
            "tcp": tcp,
            "engine": mock.upstream.strip_prefix("unix:").unwrap(),
            "max_reply_tokens": 6400,
        })
    );
    let remote = Mock::start(Script::Json("{}")).await;
    let other = Gateway::start(&remote, "").await;
    assert_eq!(get(&other.unix, path, &[BENCH_AUTH]).await.status, 409);

    assert_eq!(
        get(&gw.unix, path, &[BENCH_AUTH]).await.json()["instance"],
        instance
    );
}

/// A request refused for its metrics key.
fn unauthorized(reply: &Reply) {
    assert_eq!(reply.status, 401);
    assert_eq!(
        reply.json(),
        serde_json::json!({"error": {"message": "missing or unknown metrics key", "type": "authentication_error",
                                     "code": "invalid_api_key"}})
    );
}

#[tokio::test]
async fn metrics_need_the_metrics_key_on_tcp_and_none_on_the_private_socket() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "").await;
    // Every user of the host reaches the TCP port: the tenants and their traffic stay behind the key, which no
    // tenant's key replaces.
    for headers in [
        &[][..],
        &[("authorization", "Bearer metrics-key2")],
        &[("authorization", "Basic bWV0cmljcy1rZXk=")],
        &[AGENTS_AUTH],
    ] {
        unauthorized(&get(&gw.tcp, "/metrics", headers).await);
    }
    // The socket's file mode keeps other users out, as for its tenant's requests.
    for (target, headers) in [(&gw.tcp, &[METRICS_AUTH][..]), (&gw.unix, &[])] {
        let reply = get(target, "/metrics", headers).await;
        assert_eq!(reply.status, 200);
        let content_type = reply.header("content-type").unwrap();
        assert!(content_type.starts_with("application/openmetrics-text"));
        assert!(
            reply
                .text()
                .contains("flatshare_gateway_request_outcomes_total")
        );
    }
    // Liveness and readiness say nothing of the traffic and stay open.
    assert_eq!(get(&gw.tcp, "/health", &[]).await.status, 200);
    assert_eq!(get(&gw.tcp, "/ready", &[]).await.status, 200);
    // The refusals are counted, as any request the gateway answers.
    let refused =
        "flatshare_gateway_requests_total{tenant=\"\",route=\"other\",class=\"\",status=\"401\"}";
    gw.await_metric(refused, 4.0).await;
}

#[tokio::test]
async fn the_engines_metrics_are_relayed_under_the_same_rule() {
    let mock = Mock::start_unix(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "").await;
    unauthorized(&get(&gw.tcp, "/metrics/engine", &[]).await);
    for (target, headers) in [(&gw.tcp, &[METRICS_AUTH][..]), (&gw.unix, &[])] {
        let reply = get(target, "/metrics/engine", headers).await;
        assert_eq!(reply.status, 200);
        assert_eq!(reply.header("content-type"), Some(ENGINE_METRICS_TYPE));
        assert_eq!(reply.text(), ENGINE_METRICS);
    }
    let gone = Gateway::start_upstream(&unix_upstream(&socket_path()), "").await;
    let reply = get(&gone.unix, "/metrics/engine", &[]).await;
    reply.error(502, "upstream_unavailable");
}

#[tokio::test]
async fn requests_and_events_show_in_their_series() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "").await;
    chat(&gw.tcp, &[AGENTS_AUTH]).await;
    chat(&gw.tcp, &[]).await;
    let event =
        r#"{"event_id":"e-1","session_id":"s","at_ms":1,"source":"client","type":"turn_started"}"#;
    post(&gw.tcp, "/v1/events", &[AGENTS_AUTH], event).await;
    gw.await_metric(&outcome("background", "completed"), 1.0)
        .await;
    let text = gw.metrics().await;
    for series in [
        "requests_total{tenant=\"agents\",route=\"/v1/chat/completions\",class=\"background\",status=\"200\"} 1",
        "requests_total{tenant=\"\",route=\"/v1/chat/completions\",class=\"\",status=\"401\"} 1",
        "overhead_seconds_count{route=\"/v1/chat/completions\"} 1",
        "overhead_seconds_bucket{le=\"0.002\",route=\"/v1/chat/completions\"}",
        "request_body_seconds_count{route=\"/v1/chat/completions\"} 1",
        "first_byte_seconds_count{class=\"background\"} 1",
        "duration_seconds_count{class=\"background\"} 1",
        "streams_active{class=\"background\"} 0",
        "sanitized_total{field=\"priority\"} 0",
        "sanitized_total{field=\"x-flatshare-session-id\"} 0",
        "sanitized_total{field=\"x-flatshare-*\"} 0",
        "class_clamped_total 0",
        "upstream_errors_total{kind=\"timeout\"} 0",
        "events_total{type=\"turn_started\",source=\"client\",duplicate=\"false\"} 1",
        "usage_tokens_total{class=\"background\",kind=\"prompt\"} 0",
        "node_ready 1",
    ] {
        assert!(
            text.contains(&format!("\nflatshare_gateway_{series}")),
            "{series}\n{text}"
        );
    }
}

/// A count that a policy does not keep is absent, not zero.
#[tokio::test]
async fn each_policy_exports_its_own_series() {
    let mock = Mock::start(Script::Json("{}")).await;
    let cap = "[admission]\npolicy = \"static-cap\"\nbackground_max_in_flight = 4";
    let lifecycle = "[admission]\npolicy = \"lifecycle\"\nheadroom_tokens = 1024\n\
                     critical_prefill_budget_ms = 150\ndegrade_max_tokens = 16";
    let every_policys = [
        "admission_admitted_total{class=\"background\"} 0",
        "admission_waiting{class=\"realtime\"} 0",
        "admission_wait_seconds_count{class=\"interactive\"} 0",
        "admission_refused_total{class=\"background\",reason=\"timeout\"} 0",
        "admission_resubmits_total{class=\"background\"} 0",
        "admission_discarded_tokens_total{class=\"background\"} 0",
    ];
    let lifecycles_alone = [
        "admission_deferred_total{reason=\"headroom\"} 0",
        "admission_deferral_seconds_count{reason=\"critical\"} 0",
        "admission_aged_total{oversize=\"true\"} 0",
        "admission_degraded_total 0",
        "admission_false_alarms_total 0",
        "admission_false_alarm_token_seconds_total 0",
        "realtime_sessions{state=\"critical\"} 0",
        "realtime_state_timeouts_total{state=\"playback\"} 0",
    ];
    for (top, a_policys, a_lifecycles) in [
        ("", false, false),
        (cap, true, false),
        (lifecycle, true, true),
    ] {
        let text = Gateway::start(&mock, top).await.metrics().await;
        for (series, exported) in [
            (&every_policys[..], a_policys),
            (&lifecycles_alone, a_lifecycles),
        ] {
            for series in series {
                let found = text.contains(&format!("\nflatshare_gateway_{series}"));
                assert_eq!(found, exported, "{top}: {series}\n{text}");
            }
        }
        if top.is_empty() {
            assert!(
                !text.contains("_admission_") && !text.contains("_realtime_"),
                "{text}"
            );
        }
    }
}
