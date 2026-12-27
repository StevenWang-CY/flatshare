//! The intake: requests in flight in all, by class and by tenant, refused before their bodies are read; the budget of
//! the bodies the gateway holds, taken as their bytes arrive; and the bound on the requests waiting at the admission
//! point.

use std::time::Duration;

use crate::common::*;

const HELD: [(&str, &str); 2] = [AGENTS_AUTH, (GATE, "1")];

/// Each bound, with one of the agents' requests holding it: the next is refused at once, its body, declared or
/// chunked, never read, and the requests the bound does not count go on.
#[tokio::test]
async fn a_request_past_a_bound_is_refused_before_its_body_is_read_and_the_others_go_on() {
    let small = format!(
        "[tenants.small]\nkeys_sha256 = [\"{}\"]\ndefault_class = \"background\"\nmax_in_flight = 1",
        key_digest("small-key")
    );
    let small_auth = ("authorization", "Bearer small-key");
    for (top, auth, status, code, kind, others) in [
        (
            "max_in_flight = 1",
            AGENTS_AUTH,
            503,
            "in_flight_limit",
            "server_error",
            503,
        ),
        (
            "[classes.background]\nmax_in_flight = 1",
            AGENTS_AUTH,
            503,
            "class_in_flight_limit",
            "server_error",
            200,
        ),
        (
            &small,
            small_auth,
            429,
            "tenant_in_flight_limit",
            "rate_limit_error",
            200,
        ),
    ] {
        let mock = Mock::start(Script::Json("{}")).await;
        let gw = Gateway::start(&mock, top).await;
        let held = spawn_chat(&gw.tcp, &[auth, (GATE, "1")]);
        mock.await_requests(1).await;
        gw.await_metric(&in_flight("background"), 1.0).await;
        let key = auth.1.trim_start_matches("Bearer ");
        for framing in ["Content-Length: 100000", "Transfer-Encoding: chunked"] {
            let (reply, after) = slow_chat(&gw.tcp, key, framing, std::iter::empty()).await;
            reply.refusal(status, code);
            assert_eq!(reply.json()["error"]["type"], kind);
            assert!(after < Duration::from_secs(1), "refused after {after:?}");
        }
        assert_eq!(
            mock.requests().len(),
            1,
            "no refused request reached the engine"
        );
        // The other classes, and for a tenant's bound the other tenants of its class.
        let mut elsewhere = vec![(&gw.unix, &[][..]), (&gw.tcp, &[BENCH_AUTH])];
        if auth == small_auth {
            elsewhere.push((&gw.tcp, &[AGENTS_AUTH]));
        }
        for (target, headers) in elsewhere {
            assert_eq!(chat(target, headers).await.status, others, "{code}");
        }
        mock.release(1);
        all_ok([held]).await;
        gw.await_metric(&in_flight("background"), 0.0).await;
        assert_eq!(chat(&gw.tcp, &[auth]).await.status, 200);
    }
}

#[tokio::test]
async fn bodies_take_their_bytes_from_one_budget_as_they_arrive() {
    let mock = Mock::start(Script::Json("{}")).await;
    let top = "max_body_bytes = 1000\nmax_buffered_body_bytes = 1000";
    let gw = Gateway::start(&mock, top).await;
    let six_hundred = format!("{:<600}", CHAT);
    let held = spawn_post(&gw.tcp, &HELD, &six_hundred);
    mock.await_requests(1).await;
    let bytes = "flatshare_gateway_buffered_body_bytes";
    gw.await_metric(bytes, 600.0).await;
    // A declared length the budget cannot hold is refused before a byte of it is read.
    let framing = "Content-Length: 600";
    let (reply, _) = slow_chat(&gw.tcp, AGENTS_KEY, framing, std::iter::empty()).await;
    reply.refusal(503, "body_budget_exhausted");
    // A chunked body takes its bytes as they come: 300 fit beside the 600 held, 300 more do not.
    let chunk = format!("{:x}\r\n{}\r\n", 300, "y".repeat(300)).into_bytes();
    let pause = Duration::from_millis(100);
    let parts = std::iter::repeat_with(move || {
        std::thread::sleep(pause);
        chunk.clone()
    });
    let framing = "Transfer-Encoding: chunked";
    let (reply, after) = slow_chat(&gw.tcp, AGENTS_KEY, framing, parts.take(2)).await;
    reply.refusal(503, "body_budget_exhausted");
    assert!(after >= 2 * pause, "after the second chunk");
    gw.await_metric(bytes, 600.0).await;
    // The held request's bytes come back when it ends, and a body of the same size fits again.
    mock.release(1);
    all_ok([held]).await;
    gw.await_metric(bytes, 0.0).await;
    all_ok([spawn_post(&gw.tcp, &[AGENTS_AUTH], &six_hundred)]).await;
    gw.await_metric(bytes, 0.0).await;
}

/// `max_queued` bounds all the admission queues together, `queue_limit` each class's.
#[tokio::test]
async fn the_admission_queues_hold_at_most_their_bounds() {
    let cap = "[admission]\npolicy = \"static-cap\"\nbackground_max_in_flight = 1";
    for (top, reason, named) in [
        (format!("max_queued = 2\n{cap}"), "max_queued", "max_queued"),
        (
            format!("{cap}\nqueue_limit = 2"),
            "queue_full",
            "background requests is full",
        ),
    ] {
        let mock = Mock::start(Script::Json("{}")).await;
        let gw = Gateway::start(&mock, &top).await;
        let mut replies = vec![spawn_chat(&gw.tcp, &HELD)];
        mock.await_requests(1).await;
        for n in [1.0, 2.0] {
            replies.push(spawn_chat(&gw.tcp, &HELD));
            gw.await_metric(&waiting("background"), n).await;
        }
        let full = chat(&gw.tcp, &HELD).await;
        let message = full.refusal(429, "queue_full");
        assert!(message.contains(named), "{message}");
        assert_eq!(full.json()["error"]["type"], "rate_limit_error");
        let refused = format!(
            "flatshare_gateway_admission_refused_total{{class=\"background\",reason=\"{reason}\"}}"
        );
        gw.await_metric(&refused, 1.0).await;
        // Realtime requests are not held.
        assert_eq!(chat(&gw.unix, &[]).await.status, 200);
        mock.release(3);
        all_ok(replies).await;
        assert_eq!(mock.requests().len(), 4);
    }
}
