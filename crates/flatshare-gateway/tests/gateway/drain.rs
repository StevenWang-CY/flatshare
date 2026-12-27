//! A drain: what a stopping or reloading gateway does with the requests in flight. Realtime and interactive ones finish
//! within the drain timeout; background ones are cut `background_drain_s` into it, so that no agent turn holds up a
//! stop or a reload.

use std::time::{Duration, Instant};

use tokio::net::TcpStream;

use crate::common::*;

const DRAIN: &str = "drain_timeout_s = 5\nbackground_drain_s = 0.3";
const GRACE: Duration = Duration::from_millis(300);

fn assert_at_the_cut(after: Duration) {
    assert!(
        after >= GRACE && after < GRACE * 3,
        "{after:?} into the drain"
    );
}

#[tokio::test]
async fn a_drain_cuts_background_streams_and_lets_realtime_and_interactive_ones_finish() {
    let mut mock = Mock::start(Script::sse(events(30), 50)).await;
    let mut gw = Gateway::start(&mock, DRAIN).await;
    let realtime = Stream::begin(&gw.unix, &[]).await;
    let interactive = Stream::begin(&gw.tcp, &[BENCH_AUTH]).await;
    let background = Stream::begin(&gw.tcp, &[AGENTS_AUTH, (TAG, "bg")]).await;

    let stopping = Instant::now();
    gw.shut_down();
    let streams =
        async { tokio::join!(realtime.finish(), interactive.finish(), background.finish()) };
    let (realtime, interactive, background) = soon(streams).await;

    // The background stream ends at the cut: the bytes relayed so far, then the error event, then an abort.
    assert_at_the_cut(background.at - stopping);
    let relayed = String::from_utf8_lossy(&background.bytes)
        .matches("\"n\":")
        .count();
    let message = background.cut(&events(relayed).concat(), "draining", 503);
    assert!(
        message.contains("background requests end 0.3s into its drain"),
        "{message}"
    );
    assert_at_the_cut(mock.dropped("bg").await - stopping);
    for stream in [realtime, interactive] {
        assert!(!stream.broken);
        assert_eq!(stream.bytes, events(30).concat());
    }
    let errors = "flatshare_gateway_error_events_total{class=\"background\",type=";
    assert_metrics(
        &gw.stopped().await,
        &[
            (&outcome("background", "drained"), 1.0),
            (&outcome("realtime", "completed"), 1.0),
            (&outcome("interactive", "completed"), 1.0),
            (&format!("{errors}\"draining\"}}"), 1.0),
            (&format!("{errors}\"upstream_unavailable\"}}"), 0.0),
        ],
    );
}

/// Its client had connected, but not yet sent its request.
#[tokio::test]
async fn a_request_on_a_connection_accepted_just_before_a_drain_is_answered() {
    let mock = Mock::start(Script::Json("{}")).await;
    let mut gw = Gateway::start(&mock, DRAIN).await;
    let (mut client, _connection) = connect(&gw.tcp).await.unwrap();
    // The gateway accepts it, and then begins to drain.
    tokio::time::sleep(Duration::from_millis(20)).await;
    gw.shut_down();
    tokio::time::sleep(Duration::from_millis(10)).await;
    let request = request("POST", COMPLETIONS, &[AGENTS_AUTH], CHAT);
    let response = client.send_request(request).await.unwrap();
    assert_eq!(response.status(), 200);
    gw.stopped().await;
}

#[tokio::test]
async fn background_requests_without_a_response_at_the_cut_get_503_with_retry_after() {
    let mut mock = Mock::start(Script::Json("{}")).await;
    let top =
        format!("{DRAIN}\n[admission]\npolicy = \"static-cap\"\nbackground_max_in_flight = 1");
    let mut gw = Gateway::start(&mock, &top).await;
    // One waits for the engine's response headers, and one at the admission point.
    let upstream = spawn_chat(&gw.tcp, &[AGENTS_AUTH, (TAG, "bg1"), (GATE, "1")]);
    mock.await_requests(1).await;
    let queued = spawn_chat(&gw.tcp, &[AGENTS_AUTH, (TAG, "bg2")]);
    gw.await_metric(&waiting("background"), 1.0).await;
    let stopping = Instant::now();
    gw.shut_down();
    for reply in [upstream, queued] {
        let reply = soon(reply).await.unwrap();
        reply.refusal(503, "draining");
        assert_eq!(reply.json()["error"]["type"], "server_error");
    }
    assert_at_the_cut(stopping.elapsed());
    mock.dropped("bg1").await;
    assert_eq!(
        mock.tags(),
        ["bg1"],
        "the waiting request never reached the engine"
    );
    let answered = "flatshare_gateway_requests_total{tenant=\"agents\",route=\"/v1/chat/completions\",\
                    class=\"background\",status=\"503\"}";
    assert_metrics(
        &gw.stopped().await,
        &[
            (&outcome("background", "drained"), 2.0),
            (answered, 2.0),
            (&waiting("background"), 0.0),
        ],
    );
}

#[tokio::test]
async fn a_draining_gateway_accepts_nothing_and_a_background_request_may_end_within_its_grace() {
    let mock = Mock::start(Script::sse(events(4), 50)).await;
    let mut gw = Gateway::start(&mock, DRAIN).await;
    let background = Stream::begin(&gw.tcp, &[AGENTS_AUTH]).await;
    gw.shut_down();
    let Target::Tcp(addr) = gw.tcp else {
        unreachable!("the TCP listener")
    };
    let refused = async {
        while TcpStream::connect(addr).await.is_ok() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    soon(refused).await;
    let background = background.finish().await;
    assert!(!background.broken);
    assert_eq!(background.bytes, events(4).concat());
    assert_metrics(
        &gw.stopped().await,
        &[
            (&outcome("background", "completed"), 1.0),
            (&outcome("background", "drained"), 0.0),
        ],
    );
}
