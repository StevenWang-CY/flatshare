//! The evaluation's lifecycle policy: lifecycle events through `/v1/events`, then requests. The pool is 1,000 tokens
//! and a turn's headroom 200, so one armed session leaves background requests 800: one of about 600 tokens fits, two
//! do not, and one of about 900 does not even alone.

use std::time::{Duration, Instant};

use crate::common::*;

const SESSION: (&str, &str) = ("x-session-id", "voice-RM_a1B2c3");
/// The headroom alone.
const HEADROOM: &str = "headroom_tokens = 200\nthrottle = false\ndegrade = false";
/// Degrade alone: nothing keeps a background request from taking the pool.
const DEGRADE: &str =
    "headroom = false\nthrottle = false\nheadroom_tokens = 200\ndegrade_max_tokens = 16";

/// A background request of about `tokens` at 4 bytes a token, named `tag`, whose answer the engine holds. A cold
/// prefill of 600 takes 55 ms by the policy's cost model.
fn background(gw: &Gateway, tag: &str, tokens: usize) -> tokio::task::JoinHandle<Reply> {
    let prompt = "x".repeat(tokens * 4 - 50);
    let body = format!(r#"{{"model":"qwen","prompt":"{prompt}"}}"#);
    spawn_post(&gw.tcp, &[AGENTS_AUTH, (TAG, tag), (GATE, "1")], &body)
}

fn lifecycle(keys: &str) -> String {
    format!("[admission]\npolicy = \"lifecycle\"\npool_tokens = 1000\n{keys}")
}

/// The throttle alone, which reads no pool.
fn throttle(budget_ms: u32) -> String {
    format!(
        "[admission]\npolicy = \"lifecycle\"\nheadroom = false\ndegrade = false\n\
         critical_prefill_budget_ms = {budget_ms}"
    )
}

/// Posts the voice worker's events, each `(session, type)`, in one batch.
async fn happened(gw: &Gateway, events: impl IntoIterator<Item = (&str, &str)>) {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let events: Vec<String> = events
        .into_iter()
        .map(|(session, kind)| {
            let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            format!(
                r#"{{"event_id":"vw-{id}","session_id":"{session}","at_ms":1792650010000,"source":"voice-worker",
                    "type":"{kind}","played_ms":0}}"#
            )
        })
        .collect();
    let body = format!("[{}]", events.join(","));
    let reply = post(&gw.unix, "/v1/events", &[], &body).await;
    assert_eq!(reply.status, 202, "{:?}", reply.body);
}

async fn event(gw: &Gateway, kind: &str) {
    happened(gw, [(SESSION.1, kind)]).await;
}

fn sessions(state: &str) -> String {
    format!("flatshare_gateway_realtime_sessions{{state=\"{state}\"}}")
}

fn admission(series: &str) -> String {
    format!("flatshare_gateway_admission_{series}")
}

#[tokio::test]
async fn background_waits_while_a_turn_is_imminent_and_goes_after_it() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, &lifecycle(HEADROOM)).await;
    let running = background(&gw, "bg1", 600);
    mock.await_requests(1).await;
    // The user starts speaking: the next background turn waits, and the running one goes on.
    event(&gw, "user_speech_started").await;
    gw.await_metric(&sessions("user_speaking"), 1.0).await;
    let deferred = background(&gw, "bg2", 600);
    gw.await_metric(&waiting("background"), 1.0).await;
    gw.await_metric(&admission("deferred_total{reason=\"headroom\"}"), 1.0)
        .await;
    event(&gw, "user_turn_ended").await;
    gw.await_metric(&sessions("critical"), 1.0).await;
    // The realtime request goes at once, past the waiting background request.
    assert_eq!(chat(&gw.unix, &[SESSION, (TAG, "rt")]).await.status, 200);
    assert_eq!(mock.tags(), ["bg1", "rt"]);
    // The reply's first audio ends the turn's claim: the deferred request goes.
    event(&gw, "playback_started").await;
    mock.await_requests(3).await;
    mock.release(2);
    all_ok([running, deferred]).await;
    event(&gw, "playback_ended").await;
    gw.await_metric(&sessions("idle"), 1.0).await;
    gw.assert_metrics(&[
        (
            &admission("deferral_seconds_count{reason=\"headroom\"}"),
            1.0,
        ),
        (&admission("false_alarms_total"), 0.0),
        (&admission("degraded_total"), 0.0),
        (&admission("aged_total{oversize=\"false\"}"), 0.0),
        (
            "flatshare_gateway_realtime_state_timeouts_total{state=\"critical\"}",
            0.0,
        ),
    ])
    .await;
}

#[tokio::test]
async fn the_critical_window_spends_a_budget_of_predicted_prefill_time() {
    let mock = Mock::start(Script::Json("{}")).await;
    // 100 ms of prefill per window, and each cold 600-token prompt takes 55 ms.
    let gw = Gateway::start(&mock, &throttle(100)).await;
    event(&gw, "user_turn_ended").await;
    gw.await_metric(&sessions("critical"), 1.0).await;
    let first = background(&gw, "bg1", 600);
    mock.await_requests(1).await;
    let second = background(&gw, "bg2", 600);
    gw.await_metric(&waiting("background"), 1.0).await;
    gw.await_metric(&admission("deferred_total{reason=\"critical\"}"), 1.0)
        .await;
    // A lost playback_started: playback_ended still ends the window.
    event(&gw, "playback_ended").await;
    mock.await_requests(2).await;
    mock.release(2);
    all_ok([first, second]).await;
}

#[tokio::test]
async fn without_events_a_realtime_request_is_its_own_critical_window() {
    let mock = Mock::start(Script::Json("{}")).await;
    // The throttle admits no background prefill in a window.
    let gw = Gateway::start(&mock, &throttle(0)).await;
    let voice = spawn_chat(&gw.unix, &[SESSION, (GATE, "1")]);
    mock.await_requests(1).await;
    gw.await_metric(&sessions("critical"), 1.0).await;
    let deferred = background(&gw, "bg", 600);
    gw.await_metric(&waiting("background"), 1.0).await;
    // The reply ends, and with it the window: nothing else would end it.
    mock.release(1);
    all_ok([voice]).await;
    mock.await_requests(2).await;
    gw.await_metric(&sessions("critical"), 0.0).await;
    gw.await_metric(&sessions("idle"), 0.0).await;
    mock.release(1);
    all_ok([deferred]).await;
}

#[tokio::test]
async fn aging_admits_a_deferred_request_after_max_defer_s() {
    let mock = Mock::start(Script::Json("{}")).await;
    let keys = format!("{HEADROOM}\nmax_defer_s = 0.3");
    let gw = Gateway::start(&mock, &lifecycle(&keys)).await;
    event(&gw, "user_speech_started").await;
    gw.await_metric(&sessions("user_speaking"), 1.0).await;
    // 900 tokens cannot go beside the turn's headroom even alone: only aging lets them in.
    let started = Instant::now();
    let oversize = background(&gw, "big", 900);
    mock.await_requests(1).await;
    assert!(started.elapsed() >= Duration::from_millis(300));
    gw.await_metric(&admission("aged_total{oversize=\"true\"}"), 1.0)
        .await;
    // A request that then waits for the headroom ages too, without being oversize: alone it would fit.
    let behind = background(&gw, "small", 600);
    mock.await_requests(2).await;
    gw.await_metric(&admission("aged_total{oversize=\"false\"}"), 1.0)
        .await;
    mock.release(2);
    all_ok([oversize, behind]).await;
    let deferrals = admission("deferral_seconds_count{reason=\"headroom\"}");
    gw.await_metric(&deferrals, 2.0).await;
    let refused = admission("refused_total{class=\"background\",reason=\"timeout\"}");
    gw.assert_metrics(&[(&refused, 0.0)]).await;
}

/// A realtime reply is capped while the headroom is not kept, at the lower of degrade's cap and the deployment's; with
/// the pool free only the deployment's holds.
#[tokio::test]
async fn degrade_caps_a_realtime_reply_when_the_headroom_was_not_kept() {
    for (top, free) in [
        ("", 200),
        ("\n[classes.realtime]\nmax_reply_tokens = 64", 64),
    ] {
        let mock = Mock::start(Script::Json("{}")).await;
        let gw = Gateway::start(&mock, &(lifecycle(DEGRADE) + top)).await;
        // Chat Completions' both limits, as its engine reads the first that is set.
        let limits = async || {
            let asked =
                r#"{"model":"qwen","messages":[],"max_completion_tokens":200,"max_tokens":200}"#;
            let reply = post(&gw.unix, COMPLETIONS, &[SESSION], asked).await;
            assert_eq!(reply.status, 200);
            let body = mock.last().json();
            [
                body["max_tokens"].clone(),
                body["max_completion_tokens"].clone(),
            ]
        };
        assert_eq!(limits().await, [free; 2]);
        let large = background(&gw, "bg", 900);
        mock.await_requests(2).await;
        assert_eq!(limits().await, [16; 2]);
        gw.await_metric(&admission("degraded_total"), 1.0).await;
        mock.release(1);
        all_ok([large]).await;
        // The request leaves the admission point just before its outcome is counted.
        gw.await_metric(&outcome("background", "completed"), 1.0)
            .await;
        assert_eq!(limits().await, [free; 2]);
    }
}

#[tokio::test]
async fn a_state_no_event_ends_times_out_and_its_arming_is_a_false_alarm() {
    let mock = Mock::start(Script::Json("{}")).await;
    let keys = format!("{HEADROOM}\nstate_timeout_s = 0.3");
    let gw = Gateway::start(&mock, &lifecycle(&keys)).await;
    let running = background(&gw, "bg1", 600);
    mock.await_requests(1).await;
    // A cough: speech onset, and no turn after it.
    event(&gw, "user_speech_started").await;
    let held = background(&gw, "bg2", 600);
    gw.await_metric(&waiting("background"), 1.0).await;
    let timeouts = "flatshare_gateway_realtime_state_timeouts_total{state=\"user_speaking\"}";
    gw.await_metric(timeouts, 1.0).await;
    mock.await_requests(2).await;
    gw.await_metric(&sessions("user_speaking"), 0.0).await;
    gw.assert_metrics(&[(&admission("false_alarms_total"), 1.0)])
        .await;
    // About 600 tokens held back for most of the 0.3 s.
    let cost = metric(
        &gw.metrics().await,
        &admission("false_alarm_token_seconds_total"),
    );
    assert!((60.0..=600.0).contains(&cost.unwrap()), "{cost:?}");
    mock.release(2);
    all_ok([running, held]).await;
}

#[tokio::test]
async fn a_new_session_in_a_full_table_takes_the_place_of_one_idle_session() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, &lifecycle(HEADROOM)).await;
    event(&gw, "user_speech_started").await;
    // 4,095 more sessions, idle, fill the table.
    let idle: Vec<String> = (1..4096).map(|n| format!("voice-{n}")).collect();
    let ended = idle.iter().map(|session| (&session[..], "playback_ended"));
    happened(&gw, ended).await;
    gw.await_metric(&sessions("idle"), 4095.0).await;
    // A new session's turn takes the place of one idle session, not of all of them.
    happened(&gw, [("voice-new", "user_turn_ended")]).await;
    gw.assert_metrics(&[
        (&sessions("idle"), 4094.0),
        (&sessions("user_speaking"), 1.0),
        (&sessions("critical"), 1.0),
    ])
    .await;
}

#[tokio::test]
async fn realtime_is_never_queued_or_refused() {
    let mock = Mock::start(Script::Json("{}")).await;
    let keys = format!("{HEADROOM}\nqueue_limit = 1");
    let gw = Gateway::start(&mock, &lifecycle(&keys)).await;
    event(&gw, "user_turn_ended").await;
    gw.await_metric(&sessions("critical"), 1.0).await;
    let oversize = background(&gw, "big", 900);
    gw.await_metric(&waiting("background"), 1.0).await;
    chat(&gw.tcp, &[AGENTS_AUTH])
        .await
        .refusal(429, "queue_full");
    for _ in 0..2 {
        assert_eq!(chat(&gw.unix, &[SESSION, (TAG, "rt")]).await.status, 200);
    }
    assert_eq!(mock.tags(), ["rt", "rt"]);
    event(&gw, "session_closed").await;
    mock.await_requests(3).await;
    mock.release(1);
    all_ok([oversize]).await;
    let refused = admission("refused_total{class=\"realtime\",reason=\"queue_full\"}");
    gw.assert_metrics(&[(&refused, 0.0)]).await;
}
