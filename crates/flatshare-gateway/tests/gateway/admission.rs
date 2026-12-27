//! The evaluation's admission policies in front of the engine: the static cap, token reservation, flow control and
//! preempt-resubmit. `lifecycle.rs` holds the lifecycle policy's, `intake.rs` the queues' bounds and `deadlines.rs`
//! their deadlines.

use http_body_util::BodyExt;

use crate::common::*;

type Headers = Vec<(&'static str, &'static str)>;

/// A background request of the agents tenant, named `tag`, whose answer the engine holds.
fn background(tag: &'static str) -> Headers {
    vec![AGENTS_AUTH, (TAG, tag), (GATE, "1")]
}

fn interactive(tag: &'static str) -> Headers {
    vec![AGENTS_AUTH, INTERACTIVE, (TAG, tag), (GATE, "1")]
}

fn counted(name: &str, class: &str) -> String {
    format!("flatshare_gateway_admission_{name}{{class=\"{class}\"}}")
}

#[tokio::test]
async fn the_static_cap_holds_background_requests_and_queues_the_rest_in_order() {
    let mock = Mock::start(Script::Json("{}")).await;
    let top = "[admission]\npolicy = \"static-cap\"\nbackground_max_in_flight = 2";
    let gw = Gateway::start(&mock, top).await;
    let mut replies = Vec::new();
    for (n, tag) in ["bg1", "bg2"].into_iter().enumerate() {
        replies.push(spawn_chat(&gw.tcp, &background(tag)));
        mock.await_requests(n + 1).await;
    }
    for (tag, held) in [("bg3", 1.0), ("bg4", 2.0)] {
        replies.push(spawn_chat(&gw.tcp, &background(tag)));
        gw.await_metric(&waiting("background"), held).await;
    }
    // Realtime requests are not held.
    assert_eq!(chat(&gw.unix, &[(TAG, "rt")]).await.status, 200);
    assert_eq!(mock.tags(), ["bg1", "bg2", "rt"]);
    // Each answer lets the next waiting request in, in arrival order.
    for n in [4, 5] {
        mock.release(1);
        mock.await_requests(n).await;
    }
    assert_eq!(mock.tags(), ["bg1", "bg2", "rt", "bg3", "bg4"]);
    mock.release(2);
    all_ok(replies).await;
    gw.await_metric(&waiting("background"), 0.0).await;
    gw.assert_metrics(&[
        (&counted("admitted_total", "background"), 4.0),
        (&counted("admitted_total", "realtime"), 1.0),
        (&counted("wait_seconds_count", "background"), 4.0),
    ])
    .await;
}

#[tokio::test]
async fn a_client_that_leaves_while_waiting_frees_its_place() {
    let mock = Mock::start(Script::Json("{}")).await;
    let top = "[admission]\npolicy = \"static-cap\"\nbackground_max_in_flight = 1\nqueue_limit = 1";
    let gw = Gateway::start(&mock, top).await;
    let first = spawn_chat(&gw.tcp, &background("bg1"));
    mock.await_requests(1).await;
    let leaving = spawn_chat(&gw.tcp, &background("bg2"));
    gw.await_metric(&waiting("background"), 1.0).await;
    leaving.abort();
    gw.await_metric(&waiting("background"), 0.0).await;
    // The queue has room again, and the request that left is never sent.
    let third = spawn_chat(&gw.tcp, &background("bg3"));
    gw.await_metric(&waiting("background"), 1.0).await;
    mock.release(2);
    all_ok([first, third]).await;
    assert_eq!(mock.tags(), ["bg1", "bg3"]);
}

/// Token reservation on a pool of 1,000 tokens, 200 of them reserved, and a prompt of about 600 at 4 bytes a token: one
/// fits beside the reservation, two do not, and one priced at its session's last usage, 50 as every answer reports,
/// fits beside another. The agents' session agent-7 has that usage.
async fn reservation(top: &str) -> (Mock, Gateway, String) {
    let usage = r#"{"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":1}}"#;
    let mock = Mock::start(Script::Json(usage)).await;
    let admission =
        "[admission]\npolicy = \"token-reservation\"\npool_tokens = 1000\nreserved_tokens = 200";
    let gw = Gateway::start(&mock, &format!("{admission}\n{top}")).await;
    let prompt = format!(r#"{{"model":"qwen","prompt":"{}"}}"#, "x".repeat(2_350));
    let learn = spawn_post(&gw.tcp, &agent_7("learn")[..3], &prompt);
    all_ok([learn]).await;
    gw.await_metric(&outcome("background", "completed"), 1.0)
        .await;
    (mock, gw, prompt)
}

fn agent_7(tag: &'static str) -> Headers {
    vec![
        AGENTS_AUTH,
        ("x-session-id", "agent-7"),
        (TAG, tag),
        (GATE, "1"),
    ]
}

#[tokio::test]
async fn token_reservation_prices_a_request_by_its_own_tenants_sessions_last_usage() {
    let (mock, gw, prompt) = reservation("").await;
    let first = spawn_post(&gw.tcp, &background("bg1"), &prompt);
    mock.await_requests(2).await;
    // agent-7's request goes beside another; one of no known session waits, and so does the voice tenant's agent-7,
    // another session.
    let priced = spawn_post(&gw.tcp, &agent_7("priced"), &prompt);
    mock.await_requests(3).await;
    let second = spawn_post(&gw.tcp, &background("bg2"), &prompt);
    gw.await_metric(&waiting("background"), 1.0).await;
    let mut voice = agent_7("voice");
    voice[0] = ("x-flatshare-class", "background");
    let voice = spawn_post(&gw.unix, &voice, &prompt);
    gw.await_metric(&waiting("background"), 2.0).await;
    assert_eq!(mock.tags(), ["learn", "bg1", "priced"]);
    for n in [4, 5] {
        mock.release(2);
        mock.await_requests(n).await;
    }
    all_ok([first, priced, second, voice]).await;
    assert_eq!(mock.tags(), ["learn", "bg1", "priced", "bg2", "voice"]);
}

#[tokio::test]
async fn an_untrusted_flood_of_sessions_leaves_the_trusted_tenants_usage() {
    let flood = format!(
        "[tenants.flood]\nkeys_sha256 = [\"{}\"]\ndefault_class = \"background\"",
        key_digest("flood-key")
    );
    let (mock, gw, prompt) = reservation(&flood).await;
    // An untrusted tenant names 4,096 sessions, one prompt_cache_key each, as many as the table holds. They go over one
    // connection: macOS has 16,384 ports, and a closed connection keeps its own for half a minute.
    let (mut client, _connection) = connect(&gw.tcp).await.unwrap();
    for n in 0..4096 {
        let body = format!(r#"{{"model":"qwen","prompt":"x","prompt_cache_key":"k-{n}"}}"#);
        let auth = ("authorization", "Bearer flood-key");
        let request = request("POST", "/v1/completions", &[auth], &body);
        client.ready().await.unwrap();
        let response = client.send_request(request).await.unwrap();
        assert_eq!(response.status(), 200);
        response.into_body().collect().await.unwrap();
    }
    gw.await_metric(&outcome("background", "completed"), 4097.0)
        .await;
    // agent-7's usage is still remembered: at 50 tokens, its request goes beside another.
    let other = spawn_post(&gw.tcp, &background("bg"), &prompt);
    mock.await_requests(4098).await;
    let priced = spawn_post(&gw.tcp, &agent_7("priced"), &prompt);
    mock.await_requests(4099).await;
    mock.release(2);
    all_ok([other, priced]).await;
}

fn flow_control(ceiling: u32) -> String {
    format!(
        "[admission]\npolicy = \"flow-control\"\n\
         ceilings = {{ realtime = {ceiling}, interactive = {ceiling}, background = {ceiling} }}"
    )
}

#[tokio::test]
async fn flow_control_dispatches_bands_strictly_and_each_in_arrival_order() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, &flow_control(1)).await;
    let mut replies = vec![spawn_chat(&gw.tcp, &interactive("int0"))];
    mock.await_requests(1).await;
    // Arrivals in this order, all held behind int0: nothing in flight can be shed for the realtime request.
    for (target, headers, class, held) in [
        (&gw.tcp, background("bg1"), "background", 1.0),
        (&gw.tcp, interactive("int1"), "interactive", 1.0),
        (&gw.unix, vec![(TAG, "rt1"), (GATE, "1")], "realtime", 1.0),
        (&gw.tcp, background("bg2"), "background", 2.0),
        (&gw.tcp, interactive("int2"), "interactive", 2.0),
    ] {
        replies.push(spawn_chat(target, &headers));
        gw.await_metric(&waiting(class), held).await;
    }
    for n in 2..=6 {
        mock.release(1);
        mock.await_requests(n).await;
    }
    assert_eq!(mock.tags(), ["int0", "rt1", "int1", "int2", "bg1", "bg2"]);
    mock.release(1);
    all_ok(replies).await;
}

#[tokio::test]
async fn flow_control_sheds_the_newest_background_request_for_a_blocked_realtime_one() {
    let mut mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, &flow_control(2)).await;
    let older = spawn_chat(&gw.tcp, &background("bg1"));
    mock.await_requests(1).await;
    let newer = spawn_chat(&gw.tcp, &background("bg2"));
    mock.await_requests(2).await;
    // Two in flight: the realtime request takes the newest background request's place at once.
    let voice = spawn_chat(&gw.unix, &[(TAG, "rt")]);
    newer.await.unwrap().error(429, "shed");
    mock.dropped("bg2").await;
    all_ok([voice]).await;
    assert_eq!(mock.tags(), ["bg1", "bg2", "rt"]);
    mock.release(1);
    all_ok([older]).await;
    gw.await_metric(&outcome("background", "shed"), 1.0).await;
    gw.await_metric(&outcome("background", "completed"), 1.0)
        .await;
}

#[tokio::test]
async fn a_shed_stream_is_cut_off_with_an_error() {
    let mut mock = Mock::start(Script::sse(events(5), 100)).await;
    let gw = Gateway::start(&mock, &flow_control(1)).await;
    let stream = Stream::begin(&gw.tcp, &[AGENTS_AUTH, (TAG, "bg")]).await;
    let voice = spawn_chat(&gw.unix, &[(TAG, "rt")]);
    let ended = stream.finish().await;
    assert!(ended.broken, "a shed stream must not look complete");
    mock.dropped("bg").await;
    all_ok([voice]).await;
    gw.await_metric(&outcome("background", "shed"), 1.0).await;
}

const PREEMPT: &str = "[admission]\npolicy = \"preempt-resubmit\"";

/// A background request preempted before its first byte is dropped at the engine and sent again after the realtime
/// request's first byte; background arriving meanwhile waits too; and each client gets one whole response.
#[tokio::test]
async fn preempt_resubmit_sends_background_work_again_after_the_realtime_first_byte() {
    // In prefill behind its response's headers, or before them.
    let whole = events(3).concat();
    for (script, body) in [
        (Script::sse(events(3), 5), &whole[..]),
        (Script::Json(r#"{"choices":[]}"#), br#"{"choices":[]}"#),
    ] {
        let mut mock = Mock::start(script).await;
        let gw = Gateway::start(&mock, PREEMPT).await;
        let first = spawn_chat(&gw.tcp, &background("bg1"));
        mock.await_requests(1).await;
        let voice = spawn_chat(&gw.unix, &[(TAG, "rt"), (GATE, "1")]);
        mock.dropped("bg1").await;
        let second = spawn_chat(&gw.tcp, &background("bg2"));
        gw.await_metric(&waiting("background"), 2.0).await;
        assert_eq!(mock.tags(), ["bg1", "rt"]);
        mock.release(1);
        mock.await_requests(4).await;
        let mut tags = mock.tags();
        tags[2..].sort();
        assert_eq!(tags, ["bg1", "rt", "bg1", "bg2"]);
        mock.release(2);
        for reply in [first, second, voice] {
            let reply = reply.await.unwrap();
            assert_eq!(reply.status, 200);
            assert_eq!(&reply.body[..], body, "one whole response");
        }
        let discarded = counted("discarded_tokens_total", "background");
        assert!(metric(&gw.metrics().await, &discarded).unwrap() > 0.0);
        gw.assert_metrics(&[
            (&counted("resubmits_total", "background"), 1.0),
            (&counted("admitted_total", "background"), 2.0),
        ])
        .await;
    }
}

#[tokio::test]
async fn a_background_request_already_streaming_is_never_preempted() {
    let mock = Mock::start(Script::sse(events(3), 100)).await;
    let gw = Gateway::start(&mock, PREEMPT).await;
    let stream = Stream::begin(&gw.tcp, &[AGENTS_AUTH, (TAG, "bg")]).await;
    assert_eq!(chat(&gw.unix, &[(TAG, "rt")]).await.status, 200);
    let ended = stream.finish().await;
    assert!(!ended.broken);
    assert_eq!(ended.bytes, events(3).concat());
    assert_eq!(mock.tags(), ["bg", "rt"]);
    gw.assert_metrics(&[(&counted("resubmits_total", "background"), 0.0)])
        .await;
}
