//! Deadlines: each wait of a request ends by one. When one passes, the engine's work is cancelled, the request has one
//! outcome, and its place and bytes come back. A preempted request's retries keep the deadlines of its receipt.

use std::ops::Range;
use std::time::{Duration, Instant};

use crate::common::*;

/// Waits until the class's one request has ended with `ended`, and with that alone, its place back.
async fn one_outcome(gw: &Gateway, class: &str, ended: &str) {
    gw.await_metric(&outcome(class, ended), 1.0).await;
    let text = gw.metrics().await;
    let of_class = outcome(class, "");
    let of_class = of_class.trim_end_matches("\"}");
    let outcomes: f64 = text
        .lines()
        .filter_map(|line| line.strip_prefix(of_class)?.rsplit(' ').next())
        .map(|value| value.parse::<f64>().unwrap())
        .sum();
    assert_eq!(outcomes, 1.0, "{text}");
    gw.await_metric(&in_flight(class), 0.0).await;
}

fn assert_took(took: Duration, range_ms: Range<u64>) {
    let range = Duration::from_millis(range_ms.start)..Duration::from_millis(range_ms.end);
    assert!(range.contains(&took), "{took:?}, not in {range:?}");
}

#[tokio::test]
async fn a_stream_ends_at_the_deadline_it_misses() {
    for (keys, script, relayed, named, ended) in [
        // Response headers, then silence.
        (
            "first_content_timeout_s = 0.3",
            Script::quiet(Vec::new()),
            0..1,
            "classes.background.first_content_timeout_s (0.3 s)",
            "timeout_first_content",
        ),
        // Two chunks, then silence. The idle deadline takes over from the first content's, however long that is.
        (
            "first_content_timeout_s = 60\nidle_timeout_s = 0.3",
            Script::quiet(events(2)),
            2..3,
            "idle_timeout_s",
            "timeout_idle",
        ),
        // A chunk every 50 ms, past the end.
        (
            "total_timeout_s = 0.3",
            Script::sse(events(40), 50),
            2..40,
            "total_timeout_s",
            "timeout_total",
        ),
    ] {
        let mut mock = Mock::start(script).await;
        let gw = Gateway::start(&mock, &format!("[classes.background]\n{keys}")).await;
        let started = Instant::now();
        let stream = Stream::open(&gw.tcp, &[AGENTS_AUTH]).await;
        let stream = soon(stream.finish()).await;
        assert_took(stream.at - started, 300..2000);
        // The engine's chunks, then the error event, and no clean end.
        let came = String::from_utf8_lossy(&stream.bytes)
            .matches("\"n\":")
            .count();
        assert!(relayed.contains(&came), "{came} chunks came");
        let message = stream.cut(&events(came).concat(), "upstream_timeout", 504);
        assert!(message.contains(named), "{message}");
        soon(mock.next_drop()).await;
        one_outcome(&gw, "background", ended).await;
        gw.assert_metrics(&[
            (&upstream_errors("timeout"), 1.0),
            ("flatshare_gateway_error_events_total{class=\"background\",type=\"upstream_timeout\"}", 1.0),
        ])
        .await;
    }
}

/// A class's own deadline, and the default of every class.
#[tokio::test]
async fn no_response_headers_within_the_headers_deadline_is_504() {
    for (top, named) in [
        (
            "[classes.interactive]\nheaders_timeout_s = 0.3",
            "classes.interactive.headers_timeout_s (0.3 s)",
        ),
        ("headers_timeout_s = 0.3", "headers_timeout_s (0.3 s)"),
    ] {
        let mut mock = Mock::start(Script::Slow(Duration::from_secs(10))).await;
        let gw = Gateway::start(&mock, top).await;
        let started = Instant::now();
        let reply = chat(&gw.tcp, &[BENCH_AUTH]).await;
        assert_took(started.elapsed(), 300..2000);
        let message = reply.error(504, "upstream_timeout");
        assert!(message.contains(named), "{message}");
        soon(mock.next_drop()).await;
        one_outcome(&gw, "interactive", "timeout_headers").await;
        gw.assert_metrics(&[(&upstream_errors("timeout"), 1.0)])
            .await;
    }
}

#[tokio::test]
async fn a_slow_upload_gets_408_and_never_goes_upstream() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "[classes.background]\nupload_timeout_s = 0.3").await;
    // Forty bytes announced, one every 100 ms.
    let parts = std::iter::repeat_with(|| {
        std::thread::sleep(Duration::from_millis(100));
        b"x".to_vec()
    });
    let framing = "Content-Length: 40";
    let (reply, after) = slow_chat(&gw.tcp, AGENTS_KEY, framing, parts.take(40)).await;
    reply.error(408, "upload_timeout");
    assert_took(after, 300..2000);
    assert!(mock.requests().is_empty());
    let answered = "flatshare_gateway_requests_total{tenant=\"agents\",route=\"/v1/chat/completions\",\
                    class=\"background\",status=\"408\"}";
    gw.await_metric(answered, 1.0).await;
    gw.await_metric(&in_flight("background"), 0.0).await;
    gw.await_metric("flatshare_gateway_buffered_body_bytes", 0.0)
        .await;
}

/// The policy's own `queue_timeout_s`, or the class's when that comes first.
#[tokio::test]
async fn a_request_not_admitted_by_its_queue_deadline_gets_503() {
    let cap = "[admission]\npolicy = \"static-cap\"\nbackground_max_in_flight = 1";
    for (top, by_the_policy) in [
        (format!("{cap}\nqueue_timeout_s = 0.3"), 1.0),
        (
            format!("[classes.background]\nqueue_timeout_s = 0.3\n{cap}"),
            0.0,
        ),
    ] {
        let mock = Mock::start(Script::Json("{}")).await;
        let gw = Gateway::start(&mock, &top).await;
        let first = spawn_chat(&gw.tcp, &[AGENTS_AUTH, (TAG, "bg1"), (GATE, "1")]);
        mock.await_requests(1).await;
        let started = Instant::now();
        let reply = chat(&gw.tcp, &[AGENTS_AUTH, (TAG, "bg2")]).await;
        assert_took(started.elapsed(), 300..2000);
        reply.refusal(503, "queue_timeout");
        assert_eq!(reply.json()["error"]["type"], "server_error");
        assert!(reply.header("x-request-id").is_some());
        assert!(reply.header("x-flatshare-session-id").is_some());
        gw.await_metric(&waiting("background"), 0.0).await;
        let refused =
            "flatshare_gateway_admission_refused_total{class=\"background\",reason=\"timeout\"}";
        gw.await_metric(refused, by_the_policy).await;
        assert_eq!(mock.tags(), ["bg1"], "it never reached the engine");
        mock.release(1);
        all_ok([first]).await;
        gw.await_metric(&in_flight("background"), 0.0).await;
    }
}

const PREEMPT: &str =
    "[classes.background]\nfirst_content_timeout_s = 1\n[admission]\npolicy = \"preempt-resubmit\"";

#[tokio::test]
async fn a_retry_runs_within_the_deadline_of_the_requests_receipt() {
    let mut mock = Mock::start(Script::sse(events(3), 5)).await;
    let gw = Gateway::start(&mock, PREEMPT).await;
    let started = Instant::now();
    let background = spawn_chat(&gw.tcp, &[AGENTS_AUTH, (TAG, "bg"), (GATE, "1")]);
    mock.await_requests(1).await;
    // A realtime arrival preempts it; its first byte, 100 ms on, lets it go again, and it ends well inside its second.
    let voice = spawn_chat(&gw.unix, &[(TAG, "rt"), (GATE, "1")]);
    mock.dropped("bg").await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    mock.release(1);
    mock.await_requests(3).await;
    mock.release(1);
    let reply = background.await.unwrap();
    assert_eq!(reply.status, 200);
    assert_eq!(&reply.body[..], events(3).concat());
    assert_took(started.elapsed(), 0..1000);
    all_ok([voice]).await;
    gw.await_metric(
        "flatshare_gateway_admission_resubmits_total{class=\"background\"}",
        1.0,
    )
    .await;
    one_outcome(&gw, "background", "completed").await;
}

#[tokio::test]
async fn a_retry_never_buys_a_request_more_than_its_first_deadline() {
    let mut mock = Mock::start(Script::sse(events(3), 5)).await;
    let gw = Gateway::start(&mock, PREEMPT).await;
    let started = Instant::now();
    let background = spawn_chat(&gw.tcp, &[AGENTS_AUTH, (TAG, "bg"), (GATE, "1")]);
    mock.await_requests(1).await;
    // The realtime request holds its first byte past the background request's second: the background request waits
    // to go again until its first-content deadline, counted from its receipt, not from its preemption.
    let voice = spawn_chat(&gw.unix, &[(TAG, "rt"), (GATE, "1")]);
    mock.dropped("bg").await;
    let reply = background.await.unwrap();
    assert_took(started.elapsed(), 1000..1500);
    let message = reply.refusal(503, "queue_timeout");
    assert!(
        message.contains("first_content_timeout_s (1 s)"),
        "{message}"
    );
    assert_eq!(mock.tags(), ["bg", "rt"], "never sent again");
    mock.release(1);
    all_ok([voice]).await;
    one_outcome(&gw, "background", "timeout_first_content").await;
    gw.await_metric(&waiting("background"), 0.0).await;
}
