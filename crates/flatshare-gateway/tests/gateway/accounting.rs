//! Failure-inclusive accounting: every inference request offered once, admitted once if it went upstream and ended
//! once; the service level, which failures, timeouts and hangs lower; and the engine's state, which the inference
//! canary and the clients' successes drive and `GET /ready` answers by.

use std::time::Duration;

use crate::common::*;

/// `flatshare_gateway_requests_<name>` of a tenant's class on Chat Completions, with the labels `more`.
fn requests(name: &str, tenant: &str, class: &str, more: &str) -> String {
    format!(
        "flatshare_gateway_requests_{name}{{tenant=\"{tenant}\",route=\"{COMPLETIONS}\",class=\"{class}\"{more}}}"
    )
}

fn service_level(kind: &str, class: &str) -> String {
    format!("flatshare_gateway_sli_{kind}_total{{class=\"{class}\"}}")
}

/// A realtime request whose client leaves `after_ms` its sending, before any response.
async fn left_after(gw: &Gateway, mock: &mut Mock, after_ms: u64) {
    let pending = spawn_chat(&gw.unix, &[(GATE, "1"), (TAG, "leaves")]);
    tokio::time::sleep(Duration::from_millis(after_ms)).await;
    pending.abort();
    mock.dropped("leaves").await;
}

#[tokio::test]
async fn failures_timeouts_and_hangs_lower_the_service_level() {
    let mut mock = Mock::start(Script::Json("{}")).await;
    // A hang ends at the realtime first-content deadline; the objective is the default 250 ms.
    let top = "[classes.realtime]\nfirst_content_timeout_s = 0.6";
    let gw = Gateway::start(&mock, top).await;
    // Good: answered at once.
    assert_eq!(chat(&gw.unix, &[]).await.status, 200);
    // Bad: the engine fails it.
    assert_eq!(chat(&gw.unix, &[(STATUS, "500")]).await.status, 500);
    // Bad: completed, but its first content came past the objective.
    let slow = spawn_chat(&gw.unix, &[(GATE, "1")]);
    mock.await_requests(3).await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    mock.release(1);
    all_ok([slow]).await;
    // Bad: a hang, which its deadline ends.
    let hang = chat(&gw.unix, &[(GATE, "1"), (TAG, "hang")]).await;
    assert_eq!(hang.status, 504);
    mock.dropped("hang").await;
    // Bad: its client left past the objective, with nothing yet.
    left_after(&gw, &mut mock, 400).await;
    // Not valid: the client's faults, and a client that left before the objective passed.
    assert_eq!(chat(&gw.unix, &[(STATUS, "400")]).await.status, 400);
    let invalid = post(&gw.unix, COMPLETIONS, &[], r#"{"messages":[],"n":8}"#).await;
    assert_eq!(invalid.status, 400);
    left_after(&gw, &mut mock, 50).await;

    gw.await_metric(&service_level("valid", "realtime"), 5.0)
        .await;
    gw.assert_metrics(&[
        (&service_level("good", "realtime"), 1.0),
        (&requests("offered_total", "voice", "realtime", ""), 8.0),
    ])
    .await;
    for (outcome, n) in [
        ("completed", 2.0),
        ("upstream_server_error", 1.0),
        ("timeout_first_content", 1.0),
        ("cancelled", 2.0),
        ("upstream_client_error", 1.0),
        ("invalid", 1.0),
    ] {
        let outcome = format!(",outcome=\"{outcome}\"");
        let ended = requests("terminal_total", "voice", "realtime", &outcome);
        gw.assert_metrics(&[(&ended, n)]).await;
    }
    // The other classes have no objective: their completed requests are good.
    assert_eq!(chat(&gw.tcp, &[AGENTS_AUTH]).await.status, 200);
    gw.await_metric(&service_level("good", "background"), 1.0)
        .await;
}

#[tokio::test]
async fn every_request_is_offered_once_admitted_once_and_ends_once() {
    let mock = Mock::start(Script::Json("{}")).await;
    let top =
        "max_in_flight = 2\n[admission]\npolicy = \"static-cap\"\nbackground_max_in_flight = 4";
    let gw = Gateway::start(&mock, top).await;
    // The requests offered and not ended, over all series.
    let open = async || {
        let text = gw.metrics().await;
        let sum = |name: &str| -> f64 {
            let of_name = text.lines().filter(|line| line.starts_with(name));
            of_name
                .map(|line| line.rsplit(' ').next().unwrap().parse::<f64>().unwrap())
                .sum()
        };
        sum("flatshare_gateway_requests_offered_total{")
            - sum("flatshare_gateway_requests_terminal_total{")
    };
    // Unauthenticated, and an unknown class: offered and ended with what is known of them.
    assert_eq!(chat(&gw.tcp, &[]).await.status, 401);
    let unknown = [AGENTS_AUTH, ("x-flatshare-class", "urgent")];
    assert_eq!(chat(&gw.tcp, &unknown).await.status, 400);
    // One in flight under the policy, one realtime past it, and one more refused at the intake.
    let held = spawn_chat(&gw.tcp, &[AGENTS_AUTH, (GATE, "1")]);
    mock.await_requests(1).await;
    assert_eq!(open().await, 1.0, "the request held at the engine");
    let voice = spawn_chat(&gw.unix, &[(GATE, "1")]);
    mock.await_requests(2).await;
    assert_eq!(chat(&gw.tcp, &[BENCH_AUTH]).await.status, 503);
    mock.release(2);
    all_ok([held, voice]).await;
    gw.await_metric(&in_flight("background"), 0.0).await;
    gw.await_metric(&in_flight("realtime"), 0.0).await;
    assert_eq!(open().await, 0.0);
    let (invalid, refused) = (",outcome=\"invalid\"", ",outcome=\"refused_in_flight\"");
    gw.assert_metrics(&[
        (&requests("offered_total", "", "", ""), 1.0),
        (&requests("terminal_total", "", "", invalid), 1.0),
        (&requests("terminal_total", "agents", "", invalid), 1.0),
        // Admitted through the policy, which holds background, and past it, which does not hold realtime.
        (
            &requests(
                "admitted_total",
                "agents",
                "background",
                ",admission=\"policy\"",
            ),
            1.0,
        ),
        (
            &requests("admitted_total", "voice", "realtime", ",admission=\"none\""),
            1.0,
        ),
        (
            &requests("terminal_total", "bench", "interactive", refused),
            1.0,
        ),
        (&outcome("interactive", "refused_in_flight"), 1.0),
        // A refusal for the gateway's capacity is the service's failure.
        (&service_level("valid", "interactive"), 1.0),
    ])
    .await;
}

fn state(state: &str) -> String {
    format!("flatshare_gateway_engine_state{{state=\"{state}\"}}")
}

fn probes(result: &str) -> String {
    format!("flatshare_gateway_canary_probes_total{{result=\"{result}\"}}")
}

async fn ready(gw: &Gateway) -> (u16, String) {
    let reply = get(&gw.tcp, "/ready", &[]).await;
    (reply.status.as_u16(), reply.text())
}

#[tokio::test]
async fn a_success_status_with_an_engine_error_keeps_the_gateway_warming() {
    let mock = Mock::start(Script::Json(r#"{"error":{"message":"unavailable"}}"#)).await;
    let gw = Gateway::start(&mock, "[canary]").await;
    gw.await_metric(&probes("failure"), 1.0).await;
    assert_eq!(ready(&gw).await, (503, "engine warming\n".into()));
}

#[tokio::test]
async fn the_canary_drives_the_engine_states_against_a_failing_then_recovering_engine() {
    let mock = Mock::start(Script::Json(ONE_TOKEN)).await;
    mock.set_failing(true);
    let top = "[canary]\ninterval_s = 0.1\ntimeout_s = 1\ndegraded_after = 2";
    let mut gw = Gateway::start(&mock, top).await;
    // Warming: its /health answers, but no inference has succeeded.
    gw.await_metric(&state("warming"), 1.0).await;
    gw.await_metric(&probes("failure"), 2.0).await;
    assert_eq!(ready(&gw).await, (503, "engine warming\n".into()));
    // The canary's first success serves; then two failures in a row, with nothing succeeding, degrade it.
    for (failing, now, answer) in [
        (false, "serving", (200, "ready\n")),
        (true, "degraded", (503, "engine degraded\n")),
        (false, "serving", (200, "ready\n")),
    ] {
        mock.set_failing(failing);
        gw.await_metric(&state(now), 1.0).await;
        assert_eq!(ready(&gw).await, (answer.0, answer.1.into()));
    }
    // The canary's requests are one token at the lowest class's priority, and no client's.
    let canary = mock.last();
    assert!(canary.header(CANARY).is_some());
    assert_eq!(canary.path, "/v1/completions");
    assert_eq!(canary.header("x-vllm-priority"), Some("2"));
    assert_eq!(canary.json()["max_tokens"], 1);
    let metrics = gw.metrics().await;
    assert!(
        !metrics.contains("\nflatshare_gateway_requests_offered_total{"),
        "{metrics}"
    );
    gw.shut_down();
    assert_metrics(&gw.stopped().await, &[(&state("drained"), 1.0)]);
}

#[tokio::test]
async fn a_clients_success_is_a_passing_canary_and_the_canary_waits_while_requests_succeed() {
    let mock = Mock::start(Script::Json("{}")).await;
    // Only the canary fails: the clients' requests are what show the engine serving.
    mock.fail_the_canary();
    let top = "[canary]\ninterval_s = 0.3\ntimeout_s = 1\ndegraded_after = 1";
    let gw = Gateway::start(&mock, top).await;
    gw.await_metric(&state("warming"), 1.0).await;
    assert_eq!(chat(&gw.unix, &[]).await.status, 200);
    gw.await_metric(&state("serving"), 1.0).await;
    // While requests succeed, more often than the interval, no canary is sent.
    let before = mock.canaries();
    for _ in 0..10 {
        assert_eq!(chat(&gw.unix, &[]).await.status, 200);
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(mock.canaries(), before);
    // Idle, the canary asks after its interval, fails, and with degraded_after = 1 degrades the engine; the next
    // client's success serves it again.
    gw.await_metric(&state("degraded"), 1.0).await;
    assert!(mock.canaries() > before);
    assert_eq!(chat(&gw.unix, &[]).await.status, 200);
    gw.await_metric(&state("serving"), 1.0).await;
}
