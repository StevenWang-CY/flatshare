//! `POST /v1/events`: validation, deduplication and trust.

use serde_json::json;

use crate::common::*;

const SPEECH: &str = r#"{"event_id":"vw-1","session_id":"voice-RM_a1B2c3","at_ms":1792650010000,
    "source":"voice-worker","type":"user_speech_started","confidence":0.93}"#;

#[tokio::test]
async fn events_are_validated_deduplicated_and_taken_only_from_trusted_tenants() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "").await;
    // How many of a post's events were new, and how many repeats.
    let accepted = async |target: &Target, headers: &[(&str, &str)], body: &str| {
        let reply = post(target, "/v1/events", headers, body).await;
        assert_eq!(reply.status, 202, "{:?}", reply.body);
        let answer = reply.json();
        [answer["accepted"].clone(), answer["duplicates"].clone()]
    };

    // The voice worker posts over its socket, with no key; unknown fields are ignored. Its next event is new though
    // another trusted tenant posts that event's id first, with the voice worker as its source.
    let next = SPEECH.replace("vw-1", "vw-2");
    assert_eq!(accepted(&gw.tcp, &[AGENTS_AUTH], &next).await, [1, 0]);
    for expected in [[1, 0], [0, 1]] {
        assert_eq!(accepted(&gw.unix, &[], SPEECH).await, expected);
        assert_eq!(accepted(&gw.unix, &[], &next).await, expected);
    }

    // A batch of three new events, though the first has the voice worker's id and source: the key is (tenant,
    // source, event_id), so the same event from another tenant, and the same id from another source, are other
    // events. Within the batch, a repeat is a repeat.
    let batch = format!(
        r#"[{SPEECH},
            {{"event_id":"aa-1","session_id":"s-1","at_ms":2,"source":"agentic-api","type":"tool_wait_started",
              "tool":"web_search","eta_ms":2400}},
            {{"event_id":"vw-1","session_id":"s-1","at_ms":3,"source":"client","type":"session_closed"}},
            {SPEECH}]"#
    );
    assert_eq!(accepted(&gw.tcp, &[AGENTS_AUTH], &batch).await, [3, 1]);

    // A batch with an unknown type is refused whole, naming the problem: nothing of it is recorded.
    let known =
        r#"{"event_id":"x-1","session_id":"s","at_ms":1,"source":"client","type":"turn_started"}"#;
    let unknown = known
        .replace("x-1", "x-2")
        .replace("turn_started", "user_laughed");
    let reply = post(
        &gw.tcp,
        "/v1/events",
        &[AGENTS_AUTH],
        &format!("[{known},{unknown}]"),
    )
    .await;
    let message = reply.error(400, "invalid_event");
    assert!(
        message.contains("event 1") && message.contains("user_laughed"),
        "{message}"
    );
    assert_eq!(accepted(&gw.tcp, &[AGENTS_AUTH], known).await, [1, 0]);

    // Untrusted and unauthenticated callers.
    let reply = post(&gw.tcp, "/v1/events", &[BENCH_AUTH], SPEECH).await;
    assert_eq!(
        (reply.status.as_u16(), &reply.json()["error"]["type"]),
        (403, &json!("permission_error"))
    );
    assert_eq!(post(&gw.tcp, "/v1/events", &[], SPEECH).await.status, 401);

    let metrics = gw.metrics().await;
    for (kind, source, duplicate, events) in [
        ("user_speech_started", "voice-worker", false, 4.0),
        ("user_speech_started", "voice-worker", true, 3.0),
        ("tool_wait_started", "agentic-api", false, 1.0),
        ("session_closed", "client", false, 1.0),
        ("turn_started", "client", false, 1.0),
    ] {
        let series = format!(
            "flatshare_gateway_events_total{{type=\"{kind}\",source=\"{source}\",duplicate=\"{duplicate}\"}}"
        );
        assert_metrics(&metrics, &[(&series, events)]);
    }
}
