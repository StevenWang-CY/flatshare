//! The relay: a stream passed on byte for byte, a client that leaves or stops reading, and an upstream that breaks off,
//! cannot be reached or restarts, over TCP and over a Unix socket.

use std::time::{Duration, Instant};

use bytes::Bytes;

use crate::common::*;

#[tokio::test]
async fn event_streams_pass_through_byte_for_byte() {
    // A comment, CRLF line ends, a UTF-8 character split across chunks, and two events in one chunk.
    let chat_chunks = [
        &b": keep-alive\r\n\r\n"[..],
        b"data: {\"choices\":[{\"delta\":{\"content\":\"h\xc3",
        b"\xa9llo\"},\"finish_reason\":null}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3,\
          \"prompt_tokens_details\":{\"cached_tokens\":8}}}\n\n",
        b"data: [DONE]\n\n",
    ];
    let message_chunks = [
        &b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5}}}\n\n"[..],
        b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"hi\"}}\n\n",
        b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
    ];
    let script = |chunks: &[&'static [u8]]| {
        Script::sse(
            chunks
                .iter()
                .map(|chunk| Bytes::from_static(chunk))
                .collect(),
            5,
        )
    };
    let body = r#"{"model":"qwen","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let headers = [AGENTS_AUTH, INTERACTIVE];
    for (mock, path, expected) in [
        (
            Mock::start(script(&message_chunks)).await,
            "/v1/messages",
            message_chunks.concat(),
        ),
        (
            Mock::start(script(&chat_chunks)).await,
            COMPLETIONS,
            chat_chunks.concat(),
        ),
        (
            Mock::start_unix(script(&chat_chunks)).await,
            COMPLETIONS,
            chat_chunks.concat(),
        ),
    ] {
        let gw = Gateway::start(&mock, "").await;
        assert_eq!(get(&gw.tcp, "/ready", &[]).await.status, 200);
        let reply = post(&gw.tcp, path, &headers, body).await;
        assert_eq!(reply.status, 200);
        assert_eq!(reply.header("content-type"), Some("text/event-stream"));
        assert_eq!(&reply.body[..], &expected[..]);
        assert_eq!(mock.last().path, path);
        assert_eq!(mock.last().json()["stream"], true);
        gw.await_metric(&outcome("interactive", "completed"), 1.0)
            .await;
        gw.assert_metrics(&[(
            "flatshare_gateway_first_byte_seconds_count{class=\"interactive\"}",
            1.0,
        )])
        .await;
        if path == COMPLETIONS {
            for (kind, tokens) in [("prompt", 12.0), ("completion", 3.0), ("cached", 8.0)] {
                let series = format!(
                    "flatshare_gateway_usage_tokens_total{{class=\"interactive\",kind=\"{kind}\"}}"
                );
                gw.assert_metrics(&[(&series, tokens)]).await;
            }
        }
        assert_eq!(get(&gw.tcp, "/v1/models", &[BENCH_AUTH]).await.status, 200);
    }
}

#[tokio::test]
async fn a_client_that_leaves_mid_stream_closes_the_upstream_before_its_next_chunk() {
    // The engine sends three chunks, then nothing: only the client's leaving can end the stream.
    let script = Script::quiet(events(3));
    for mut mock in [
        Mock::start(script.clone()).await,
        Mock::start_unix(script).await,
    ] {
        let gw = Gateway::start(&mock, "").await;
        let mut stream = Stream::begin(&gw.tcp, &[AGENTS_AUTH]).await;
        while stream.bytes.len() < events(3).concat().len() {
            assert!(stream.next().await);
        }
        let active = "flatshare_gateway_streams_active{class=\"background\"}";
        gw.await_metric(active, 1.0).await;
        drop(stream);
        soon(mock.next_drop()).await;
        gw.await_metric(&outcome("background", "cancelled"), 1.0)
            .await;
        gw.await_metric(active, 0.0).await;
    }
}

#[tokio::test]
async fn a_client_that_leaves_before_its_first_token_cancels_the_upstream_request() {
    // The engine holds its response's headers, or sends them and holds its first chunk.
    for (script, answered) in [
        (Script::Slow(Duration::from_secs(10)), false),
        (Script::sse(events(3), 5), true),
    ] {
        let mut mock = Mock::start(script).await;
        let gw = Gateway::start(&mock, "").await;
        let headers = [AGENTS_AUTH, (GATE, "1")];
        if answered {
            drop(Stream::open(&gw.tcp, &headers).await);
        } else {
            let pending = spawn_chat(&gw.tcp, &headers);
            mock.await_requests(1).await;
            pending.abort();
        }
        soon(mock.next_drop()).await;
        gw.await_metric(&outcome("background", "cancelled"), 1.0)
            .await;
        gw.await_metric(&in_flight("background"), 0.0).await;
        let status = if answered { 200 } else { 499 };
        let series = format!(
            "flatshare_gateway_requests_total{{tenant=\"agents\",route=\"{COMPLETIONS}\",class=\"background\",\
             status=\"{status}\"}}"
        );
        gw.await_metric(&series, 1.0).await;
    }
}

#[tokio::test]
async fn a_stalled_reader_is_cut_off_after_the_stall_timeout() {
    let mut mock = Mock::start(Script::sse(
        vec![Bytes::from(vec![b'x'; 64 << 10]); 4096],
        0,
    ))
    .await;
    let gw = Gateway::start(&mock, "stall_timeout_s = 0.3\nstream_buffer_frames = 4").await;
    let started = Instant::now();
    // The client does not read: its socket fills, then the gateway's buffer, and the stream stalls.
    let stream = Stream::open(&gw.tcp, &[AGENTS_AUTH]).await;
    let after = mock.next_drop().await - started;
    assert!(
        after >= Duration::from_millis(300),
        "aborted {after:?} after the request"
    );
    gw.await_metric(&outcome("background", "stalled"), 1.0)
        .await;
    // What was buffered still arrives, and then an error: a cut-off stream must not look complete.
    assert!(stream.finish().await.broken);
}

#[tokio::test]
async fn an_event_stream_the_upstream_breaks_off_ends_with_a_typed_error_then_an_abort() {
    let partial = Bytes::from_static(b"data: {\"choices\":[{\"del");
    // The partial event ends at a blank line, so that the error is an event of its own.
    let closed = [&partial[..], b"\n\n"].concat();
    for (chunks, relayed) in [(events(2), events(2).concat()), (vec![partial], closed)] {
        let mock = Mock::start(Script::broken(chunks)).await;
        let gw = Gateway::start(&mock, "").await;
        let ended = Stream::begin(&gw.unix, &[]).await.finish().await;
        let message = ended.cut(&relayed, "upstream_unavailable", 502);
        assert!(
            message.starts_with("the upstream stream broke off: "),
            "{message}"
        );
        gw.await_metric(&outcome("realtime", "transport_error"), 1.0)
            .await;
        gw.assert_metrics(&[
            ("flatshare_gateway_error_events_total{class=\"realtime\",type=\"upstream_unavailable\"}", 1.0),
            (&upstream_errors("body"), 1.0),
        ])
        .await;
    }
}

#[tokio::test]
async fn a_json_body_the_upstream_breaks_off_gets_no_event() {
    let partial = "{\"id\":\"c-1\",";
    let mock = Mock::start(Script::broken_json(partial)).await;
    let gw = Gateway::start(&mock, "").await;
    let ended = Stream::begin(&gw.tcp, &[AGENTS_AUTH]).await.finish().await;
    assert!(ended.broken);
    assert_eq!(ended.bytes, partial.as_bytes());
    gw.await_metric(&upstream_errors("body"), 1.0).await;
    let events =
        "flatshare_gateway_error_events_total{class=\"background\",type=\"upstream_unavailable\"}";
    gw.assert_metrics(&[(events, 0.0)]).await;
}

#[tokio::test]
async fn an_upstream_nobody_serves_is_502_and_not_ready() {
    let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let tcp = format!("http://{}", closed.local_addr().unwrap());
    drop(closed);
    // A socket file left by an engine that died, and a path with no file at all.
    let stale = socket_path();
    drop(std::os::unix::net::UnixListener::bind(&stale).unwrap());
    for (upstream, cause) in [
        (tcp, "Connection refused"),
        (unix_upstream(&stale), "Connection refused"),
        (unix_upstream(&socket_path()), "No such file or directory"),
    ] {
        let gw = Gateway::start_upstream(&upstream, "").await;
        let reply = chat(&gw.tcp, &[AGENTS_AUTH]).await;
        let message = reply.error(502, "upstream_unavailable");
        assert!(message.contains(cause), "{message}");
        assert_eq!(reply.json()["error"]["type"], "server_error");
        assert!(reply.header("x-flatshare-session-id").is_some());
        gw.await_metric(&outcome("background", "transport_error"), 1.0)
            .await;
        gw.assert_metrics(&[(&upstream_errors("connect"), 1.0)])
            .await;
        assert_eq!(get(&gw.tcp, "/ready", &[]).await.status, 503);
    }
}

#[tokio::test]
async fn while_the_engine_restarts_requests_are_503_with_retry_after_until_it_answers() {
    // The engine's socket, which nobody serves until the engine is back.
    let path = socket_path();
    let gw = Gateway::start_upstream(&unix_upstream(&path), "").await;
    // The first request finds the engine gone, and starts the probe of its /health.
    let first = chat(&gw.tcp, &[AGENTS_AUTH]).await;
    first.error(502, "upstream_unavailable");
    gw.await_metric("flatshare_gateway_node_ready", 0.0).await;
    // Until the probe answers, requests are answered at once without going upstream, and told when to come back.
    let started = Instant::now();
    let refused = chat(&gw.tcp, &[AGENTS_AUTH]).await;
    assert!(started.elapsed() < Duration::from_millis(100));
    refused.refusal(503, "upstream_not_ready");
    assert_eq!(refused.json()["error"]["type"], "server_error");
    let models = get(&gw.tcp, "/v1/models", &[AGENTS_AUTH]).await;
    models.refusal(503, "upstream_not_ready");
    assert_eq!(get(&gw.tcp, "/ready", &[]).await.status, 503);
    gw.assert_metrics(&[(&upstream_errors("connect"), 1.0)])
        .await;
    // The engine is back on its socket: once the probe answers, requests go upstream again.
    let engine = Mock::start_unix_at(&path, Script::Json("{}")).await;
    gw.await_metric("flatshare_gateway_node_ready", 1.0).await;
    assert_eq!(chat(&gw.tcp, &[AGENTS_AUTH]).await.status, 200);
    assert_eq!(engine.requests().len(), 1);
    assert_eq!(get(&gw.tcp, "/ready", &[]).await.status, 200);
}

#[tokio::test]
async fn a_connection_that_breaks_on_a_serving_engine_makes_no_request_wait() {
    let mock = Mock::start(Script::Json("{}")).await;
    mock.close_connections(1);
    let gw = Gateway::start(&mock, "").await;
    assert_eq!(chat(&gw.tcp, &[AGENTS_AUTH]).await.status, 502);
    // The probe that the failure started finds the engine serving: the next request goes upstream at once.
    assert_eq!(chat(&gw.tcp, &[AGENTS_AUTH]).await.status, 200);
    gw.assert_metrics(&[("flatshare_gateway_node_ready", 1.0)])
        .await;
}

#[tokio::test]
async fn simultaneous_readiness_checks_share_the_probe_and_retry_a_failure() {
    let mock = Mock::start_unix(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "").await;
    mock.set_healthy(false);
    assert_eq!(get(&gw.tcp, "/ready", &[]).await.status, 503);
    mock.set_healthy(true);
    let burst = (0..16).map(|_| get(&gw.tcp, "/ready", &[]));
    for reply in futures_util::future::join_all(burst).await {
        assert_eq!(reply.status, 200);
    }
    assert_eq!(mock.connections(), 1);
}

#[tokio::test]
async fn connections_to_the_upstream_are_pooled_until_the_idle_timeout() {
    let mock = Mock::start_unix(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "upstream_idle_timeout_s = 0.3").await;
    for _ in 0..3 {
        assert_eq!(chat(&gw.tcp, &[AGENTS_AUTH]).await.status, 200);
    }
    assert_eq!(mock.connections(), 1);
    // Idle past upstream_idle_timeout_s, the connection is let go and the next request opens another.
    tokio::time::sleep(Duration::from_millis(700)).await;
    assert_eq!(chat(&gw.tcp, &[AGENTS_AUTH]).await.status, 200);
    assert_eq!(mock.connections(), 2);
}
