//! Several GPU nodes behind one gateway (`[[nodes]]`), on mock engines and mock speech servers: sticky placement, call
//! and agent slots, a node failing as a whole pipeline, the calls that move and the agents held back while a node
//! covers for another, one retry before the first content and never after, and the sessions' own routes.

use serde_json::json;
use tokio::task::JoinHandle;

use crate::common::*;

const ONE_CALL: &str = "max_calls = 1\nmax_agents = \"unbounded\"";
const FILL: &str = "calls = \"fill\"";

/// Nodes `a` and `b`, and their gateway: `keys` in both entries, `top` and `placement` as [`Gateway::start_nodes`].
async fn two_nodes(keys: &str, top: &str, placement: &str) -> (TestNode, TestNode, Gateway) {
    two_nodes_of(
        [Script::Json("{}"), Script::Json("{}")],
        [keys, keys],
        top,
        placement,
    )
    .await
}

async fn two_nodes_of(
    [script_a, script_b]: [Script; 2],
    [keys_a, keys_b]: [&str; 2],
    top: &str,
    placement: &str,
) -> (TestNode, TestNode, Gateway) {
    let a = TestNode::start("a", script_a).await;
    let b = TestNode::start("b", script_b).await;
    let gw = Gateway::start_nodes(&[(&a, keys_a), (&b, keys_b)], top, placement).await;
    (a, b, gw)
}

fn placements(node: &str, class: &str, reason: &str) -> String {
    format!(
        "flatshare_gateway_placements_total{{node=\"{node}\",class=\"{class}\",reason=\"{reason}\"}}"
    )
}

fn refused(class: &str, reason: &str) -> String {
    format!("flatshare_gateway_placements_refused_total{{class=\"{class}\",reason=\"{reason}\"}}")
}

/// A node's speech server fails, or answers again, and the gateway has seen it.
async fn set_tts(gw: &Gateway, node: &TestNode, healthy: bool) {
    node.tts.set_healthy(healthy);
    let series = node_series("healthy", node.name);
    gw.await_metric(&series, f64::from(u8::from(healthy))).await;
}

/// `POST /v1/sessions` for a call of the voice tenant.
async fn place(gw: &Gateway, session: &str) -> Reply {
    let body = format!(r#"{{"session_id":"{session}","class":"realtime"}}"#);
    post(&gw.unix, "/v1/sessions", &[], &body).await
}

/// The node `POST /v1/sessions` answers for the call.
async fn node_of(gw: &Gateway, session: &str) -> String {
    let reply = place(gw, session).await;
    assert_eq!(reply.status, 200, "{:?}", reply.body);
    reply.json()["node"].as_str().unwrap().to_owned()
}

/// A voice turn of the call.
async fn turn(gw: &Gateway, session: &str) -> Reply {
    chat(&gw.unix, &[("x-session-id", session)]).await
}

/// A request of an agent's session, in the background.
fn agent(gw: &Gateway, session: &str) -> JoinHandle<Reply> {
    spawn_chat(&gw.tcp, &[AGENTS_AUTH, ("x-session-id", session)])
}

/// `session_closed` for a call, or for an agent's session.
async fn close(gw: &Gateway, session: &str) {
    let body = format!(
        r#"{{"event_id":"close-{session}","session_id":"{session}","at_ms":1792650010000,
            "source":"client","type":"session_closed"}}"#
    );
    let (target, headers) = if session.starts_with("agent") {
        (&gw.tcp, &[AGENTS_AUTH][..])
    } else {
        (&gw.unix, &[][..])
    };
    let reply = post(target, "/v1/events", headers, &body).await;
    assert_eq!(reply.status, 202, "{:?}", reply.body);
}

/// `DELETE /v1/sessions/{id}` for a call: whether it ended a placement.
async fn end(gw: &Gateway, session: &str) -> bool {
    let reply = call(
        &gw.unix,
        "DELETE",
        &format!("/v1/sessions/{session}"),
        &[],
        "",
    )
    .await;
    assert_eq!(reply.status, 200, "{:?}", reply.body);
    assert_eq!(reply.json()["session_id"], session);
    reply.json()["ended"].as_bool().unwrap()
}

async fn nodes_view(gw: &Gateway) -> serde_json::Value {
    get(&gw.unix, "/nodes", &[]).await.json()
}

#[tokio::test]
async fn without_nodes_the_gateway_places_nothing_and_exports_its_one_engine() {
    let mock = Mock::start(Script::Json("{}")).await;
    let gw = Gateway::start(&mock, "").await;
    for (method, path) in [
        ("POST", "/v1/sessions"),
        ("DELETE", "/v1/sessions/call-1"),
        ("GET", "/nodes"),
    ] {
        let session = r#"{"session_id":"call-1","class":"realtime"}"#;
        let reply = call(&gw.unix, method, path, &[], session).await;
        // The answer for a route that does not exist.
        assert_eq!(
            reply.error(404, "not_found"),
            format!("no such route: {method} {path}")
        );
    }
    let metrics = gw.metrics().await;
    assert_metrics(&metrics, &[("flatshare_gateway_node_ready", 1.0)]);
    for family in ["node_healthy", "placements", "node_sessions"] {
        let family = format!("flatshare_gateway_{family}");
        assert!(!metrics.contains(&family), "{family}");
    }
    assert_eq!(turn(&gw, "call-1").await.status, 200);
}

#[tokio::test]
async fn sessions_keep_their_node_and_calls_take_its_call_slots() {
    let (a, b, gw) = two_nodes(ONE_CALL, "", "").await;
    // A call is placed before it speaks, on the node with the fewest calls, and learns its speech servers.
    let placed = place(&gw, "call-1").await.json();
    for (field, value) in [
        ("node", "a"),
        ("class", "realtime"),
        ("stt", &a.stt.upstream),
        ("tts", &a.tts.upstream),
    ] {
        assert_eq!(placed[field], *value);
    }
    assert_eq!(
        node_of(&gw, "call-1").await,
        "a",
        "asked again, the same node"
    );
    assert_eq!(node_of(&gw, "call-2").await, "b");
    // Every node has its max_calls: a third call does not fit.
    let third = place(&gw, "call-3").await;
    third.refusal(503, "no_call_slot");
    gw.await_metric(&refused("realtime", "no_call_slot"), 1.0)
        .await;
    // Each call's turns go to its node, and only there.
    for session in ["call-1", "call-1", "call-1", "call-2"] {
        assert_eq!(turn(&gw, session).await.status, 200);
    }
    assert_eq!((a.requests(), b.requests()), (3, 1));
    // Agents' sessions spread over the nodes, the fewest agents' sessions first, and each stays where it went.
    for session in ["agent-1", "agent-2", "agent-1", "agent-1"] {
        all_ok([agent(&gw, session)]).await;
    }
    assert_eq!((a.requests(), b.requests()), (6, 2));
    let view = nodes_view(&gw).await;
    let node = &view["nodes"][0];
    assert_eq!(
        (&node["name"], &node["verdict"]),
        (&json!("a"), &json!("healthy"))
    );
    assert_eq!(
        node["sessions"],
        json!({"realtime": 1, "interactive": 0, "background": 1})
    );
    assert_eq!(node["tts"]["check"], true);
    // Unbounded: null.
    assert_eq!(node["max_agents"], json!(null));
    assert_eq!(view["sessions"], 4);
    assert_eq!(
        view["placement"],
        json!({"calls": "spread", "failover_background_max_in_flight": 0})
    );
    // The call's end frees its slot.
    close(&gw, "call-1").await;
    assert_eq!(node_of(&gw, "call-3").await, "a");
    gw.await_metric(&placements("a", "realtime", "new"), 2.0)
        .await;
}

#[tokio::test]
async fn a_node_whose_tts_fails_takes_no_new_call_and_its_calls_move_by_their_next_request() {
    // While b covers for a, one agent's request at a time goes on b.
    let (a, b, gw) = two_nodes(UNBOUNDED, "", "failover_background_max_in_flight = 1").await;
    assert_eq!(node_of(&gw, "call-1").await, "a");
    assert_eq!(turn(&gw, "call-1").await.status, 200);
    // Only its TTS fails: the node is unhealthy, its engine serving.
    set_tts(&gw, &a, false).await;
    let node = nodes_view(&gw).await["nodes"][0].clone();
    assert_eq!(node["verdict"], "unhealthy");
    assert_eq!(
        (&node["tts"]["check"], &node["engine"]["check"]),
        (&json!(false), &json!(true))
    );
    let tts = "flatshare_gateway_node_component_healthy{node=\"a\",component=\"tts\"}";
    gw.await_metric(tts, 0.0).await;
    // The call's next turn moves it, counted, and its next POST /v1/sessions names the new node.
    assert_eq!(turn(&gw, "call-1").await.status, 200);
    assert_eq!((a.requests(), b.requests()), (1, 1));
    gw.await_metric(&placements("b", "realtime", "moved"), 1.0)
        .await;
    assert_eq!(node_of(&gw, "call-1").await, "b");
    // New calls and agents go to the healthy node, which covers for a.
    assert_eq!(node_of(&gw, "call-2").await, "b");
    gw.await_metric(&node_series("covering", "b"), 1.0).await;
    all_ok([agent(&gw, "agent-1")]).await;
    assert_eq!(b.requests(), 2);
    // Healthy again after healthy_after passed checks; the moved call stays where it is.
    set_tts(&gw, &a, true).await;
    assert_eq!(node_of(&gw, "call-1").await, "b");
    assert_eq!(node_of(&gw, "call-3").await, "a");
}

#[tokio::test]
async fn a_node_whose_engine_fails_its_canary_is_unhealthy_and_its_requests_go_elsewhere() {
    let canary = "[canary]\ninterval_s = 0.05\ntimeout_s = 1\ndegraded_after = 1";
    let scripts = [Script::Json(ONE_TOKEN), Script::Json(ONE_TOKEN)];
    let (a, b, gw) = two_nodes_of(scripts, [UNBOUNDED; 2], canary, "").await;
    all_ok([agent(&gw, "agent-1")]).await;
    assert_eq!(a.requests(), 1);
    // Its process answers /health, its inference fails: the canary degrades it, and the node is unhealthy.
    a.engine.set_failing(true);
    let degraded = "flatshare_gateway_engine_state{node=\"a\",state=\"degraded\"}";
    gw.await_metric(degraded, 1.0).await;
    gw.await_metric(&node_series("healthy", "a"), 0.0).await;
    all_ok([agent(&gw, "agent-1")]).await;
    assert_eq!((a.requests(), b.requests()), (1, 1));
    gw.await_metric(&placements("b", "background", "moved"), 1.0)
        .await;
    a.engine.set_failing(false);
    gw.await_metric(&node_series("healthy", "a"), 1.0).await;
}

#[tokio::test]
async fn a_draining_node_takes_no_new_session_and_says_when_it_is_drained() {
    let drains = format!("{UNBOUNDED}\ndraining = true");
    let scripts = [Script::Json("{}"), Script::Json("{}")];
    let (a, b, gw) = two_nodes_of(scripts, [&drains, UNBOUNDED], "", "").await;
    gw.await_metric(&node_series("draining", "a"), 1.0).await;
    // a is healthy and first in the order, yet a new call, its turn and an agent's request all go to b.
    assert_eq!(node_of(&gw, "call-1").await, "b");
    assert_eq!(turn(&gw, "call-1").await.status, 200);
    all_ok([agent(&gw, "agent-1")]).await;
    assert_eq!((a.requests(), b.requests()), (0, 2));
    // a drains and, holding nothing, is drained; b does neither. /ready counts b for both roles.
    let view = nodes_view(&gw).await;
    for (node, drains) in [(0, true), (1, false)] {
        let node = &view["nodes"][node];
        assert_eq!(
            (&node["draining"], &node["drained"]),
            (&json!(drains), &json!(drains))
        );
    }
    assert_eq!(get(&gw.tcp, "/ready", &[]).await.status, 200);
}

#[tokio::test]
async fn a_moved_call_that_finds_every_survivor_at_its_max_calls_gets_503() {
    let (a, b, gw) = two_nodes(ONE_CALL, "", "").await;
    assert_eq!(node_of(&gw, "call-1").await, "a");
    assert_eq!(node_of(&gw, "call-2").await, "b");
    set_tts(&gw, &a, false).await;
    // The survivor's call slot is taken: the moved call's turn, and a new call, are refused.
    turn(&gw, "call-1").await.refusal(503, "no_call_slot");
    place(&gw, "call-4").await.refusal(503, "no_call_slot");
    assert_eq!((a.requests(), b.requests()), (0, 0));
    assert_eq!(turn(&gw, "call-2").await.status, 200);
    // A role no available node takes.
    set_tts(&gw, &b, false).await;
    let agent = agent(&gw, "agent-1").await.unwrap();
    agent.refusal(503, "no_healthy_node");
    let ready = get(&gw.tcp, "/ready", &[]).await;
    assert_eq!(ready.status, 503);
    assert_eq!(ready.text(), "no healthy node for realtime\n");
}

#[tokio::test]
async fn agents_keep_to_each_nodes_max_agents_and_one_no_node_fits_gets_503_until_a_slot_frees() {
    let scripts = [Script::Json("{}"), Script::Json("{}")];
    let (a, b, gw) = two_nodes_of(scripts, ["max_agents = 2", "max_agents = 1"], "", "").await;
    // The fewest agents' sessions first, within each node's bound: a, b, a, and then neither has a free slot.
    for session in ["agent-1", "agent-2", "agent-3"] {
        all_ok([agent(&gw, session)]).await;
    }
    let fourth = agent(&gw, "agent-4").await.unwrap();
    fourth.refusal(503, "no_agent_slot");
    assert_eq!((a.requests(), b.requests()), (2, 1));
    gw.await_metric(&refused("background", "no_agent_slot"), 1.0)
        .await;
    gw.await_metric(&outcome("background", "not_ready"), 1.0)
        .await;
    // A placed agent keeps its node, and a call is no agent: a takes one beside its two agents.
    all_ok([agent(&gw, "agent-1")]).await;
    assert_eq!(node_of(&gw, "call-1").await, "a");
    let nodes = nodes_view(&gw).await["nodes"].clone();
    for (node, agents) in [(0, 2), (1, 1)] {
        let bounds = (&nodes[node]["max_calls"], &nodes[node]["max_agents"]);
        assert_eq!(bounds, (&json!(2), &json!(agents)));
    }
    assert_eq!(
        nodes[0]["sessions"],
        json!({"realtime": 1, "interactive": 0, "background": 2})
    );
    // An agent's session_closed frees its slot, which the refused agent then takes.
    close(&gw, "agent-2").await;
    all_ok([agent(&gw, "agent-4")]).await;
    assert_eq!((a.requests(), b.requests()), (3, 2));
}

#[tokio::test]
async fn with_fill_calls_go_to_the_next_node_only_when_the_first_is_full_or_fails() {
    let (a, _b, gw) = two_nodes(UNBOUNDED, "", FILL).await;
    // a takes calls up to its max_calls (2), and b, a warm spare, only then. A call's end frees a slot on a.
    for (session, node) in [("call-1", "a"), ("call-2", "a"), ("call-3", "b")] {
        assert_eq!(node_of(&gw, session).await, node);
    }
    close(&gw, "call-1").await;
    assert_eq!(node_of(&gw, "call-4").await, "a");
    // a fails: its calls move to b while b has call slots, and a call that finds b full, moved or new, is refused as
    // with spread.
    set_tts(&gw, &a, false).await;
    assert_eq!(node_of(&gw, "call-2").await, "b");
    place(&gw, "call-4").await.refusal(503, "no_call_slot");
    place(&gw, "call-5").await.refusal(503, "no_call_slot");
    assert_eq!(nodes_view(&gw).await["placement"]["calls"], "fill");
}

#[tokio::test]
async fn a_call_ended_by_delete_frees_its_slot_at_once_and_ending_it_again_succeeds() {
    let (_a, _b, gw) = two_nodes(ONE_CALL, "", FILL).await;
    // a takes the first call and b, the warm spare, the second, covering while it carries it; a third fits neither.
    assert_eq!(node_of(&gw, "call-1").await, "a");
    assert_eq!(node_of(&gw, "call-2").await, "b");
    gw.await_metric(&node_series("covering", "b"), 1.0).await;
    place(&gw, "call-3").await.refusal(503, "no_call_slot");
    // A call's end frees its slot at once, and the spare covers no more: the next call goes to a.
    assert!(end(&gw, "call-2").await);
    gw.assert_metrics(&[(&node_series("covering", "b"), 0.0)])
        .await;
    assert!(end(&gw, "call-1").await);
    assert_eq!(node_of(&gw, "call-3").await, "a");
    // Ending a call again, one its session_closed ended, or one never placed ends nothing, and succeeds.
    close(&gw, "call-3").await;
    for session in ["call-1", "call-3", "call-9"] {
        assert!(!end(&gw, session).await, "{session}");
    }
    let ends = "flatshare_gateway_requests_total{tenant=\"voice\",route=\"/v1/sessions/{id}\",class=\"\",\
                status=\"200\"}";
    gw.await_metric(ends, 5.0).await;
}

#[tokio::test]
async fn only_its_trusted_tenant_ends_a_session_and_an_id_that_is_no_session_id_is_refused() {
    let a = TestNode::start("a", Script::Json("{}")).await;
    let gw = Gateway::start_nodes(&[(&a, ONE_CALL)], "", "").await;
    assert_eq!(node_of(&gw, "call-1").await, "a");
    let delete = async |headers: &[(&str, &str)], path: &str| {
        call(&gw.tcp, "DELETE", path, headers, "").await
    };
    let path = "/v1/sessions/call-1";
    delete(&[BENCH_AUTH], path)
        .await
        .error(403, "untrusted_tenant");
    delete(&[], path).await.error(401, "invalid_api_key");
    // A space, a byte that is no UTF-8 and 129 characters: none is a session id.
    let long = format!("/v1/sessions/{}", "c".repeat(129));
    for path in ["/v1/sessions/call%201", "/v1/sessions/%FF", &long] {
        delete(&[AGENTS_AUTH], path)
            .await
            .error(400, "invalid_session");
    }
    // Another trusted tenant's session of that id is another session, which it ends without touching the call.
    let other = delete(&[AGENTS_AUTH], path).await;
    assert_eq!(
        (other.status.as_u16(), &other.json()["ended"]),
        (200, &json!(false))
    );
    // The call holds a's one slot still, until its own tenant ends it.
    place(&gw, "call-2").await.refusal(503, "no_call_slot");
    assert!(end(&gw, "call-1").await);
    assert_eq!(node_of(&gw, "call-2").await, "a");
}

/// A node that took another's calls covers for it, and holds its agents back (`failover_background_max_in_flight` is
/// 0) until those calls end, though the other is healthy again.
#[tokio::test]
async fn a_covering_node_defers_its_agents_until_the_calls_it_took_end() {
    // A call that moved to b, and under `fill` a new one given to b, the spare, while a was down.
    for (placement, moved) in [("", true), (FILL, false)] {
        let (a, b, gw) = two_nodes(UNBOUNDED, "", placement).await;
        if moved {
            assert_eq!(node_of(&gw, "call-1").await, "a");
        }
        set_tts(&gw, &a, false).await;
        assert_eq!(turn(&gw, "call-1").await.status, 200);
        gw.await_metric(&node_series("covering", "b"), 1.0).await;
        let held = agent(&gw, "agent-1");
        gw.await_metric(&node_series("failover_waiting", "b"), 1.0)
            .await;
        // The next call goes to a, which its own calls never make cover.
        set_tts(&gw, &a, true).await;
        assert_eq!(node_of(&gw, "call-2").await, "a");
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(!held.is_finished());
        assert_eq!(b.requests(), 1, "only the call's turn reached b");
        gw.assert_metrics(&[
            (&node_series("covering", "a"), 0.0),
            (&node_series("covering", "b"), 1.0),
        ])
        .await;
        close(&gw, "call-1").await;
        all_ok([held]).await;
        gw.await_metric(&node_series("covering", "b"), 0.0).await;
        assert_eq!((a.requests(), b.requests()), (0, 2));
    }
}

#[tokio::test]
async fn an_agent_deferred_past_its_queue_deadline_gets_503_and_a_call_is_never_held_back() {
    let top = "[classes.background]\nqueue_timeout_s = 0.3";
    let (a, b, gw) = two_nodes(UNBOUNDED, top, "").await;
    assert_eq!(node_of(&gw, "call-1").await, "a");
    set_tts(&gw, &a, false).await;
    assert_eq!(turn(&gw, "call-1").await.status, 200);
    gw.await_metric(&node_series("covering", "b"), 1.0).await;
    let held = agent(&gw, "agent-1");
    gw.await_metric(&node_series("failover_waiting", "b"), 1.0)
        .await;
    // Realtime turns go on while the agents wait.
    assert_eq!(turn(&gw, "call-1").await.status, 200);
    held.await.unwrap().refusal(503, "queue_timeout");
    assert_eq!(b.requests(), 2);
}

#[tokio::test]
async fn a_realtime_request_whose_node_fails_before_its_first_content_is_sent_once_more_elsewhere()
{
    let scripts = [Script::sse(events(1), 0), Script::sse(events(3), 10)];
    // Pooled connections that idle a moment are not reused: a killed engine's are gone, as a real one's are.
    let top = "upstream_idle_timeout_s = 0.05";
    let (a, b, gw) = two_nodes_of(scripts, [UNBOUNDED; 2], top, "").await;
    assert_eq!(node_of(&gw, "call-1").await, "a");
    a.engine.close_connections(usize::MAX);
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;
    // The engine is gone before the turn's first content: the turn goes to b, whole.
    let reply = turn(&gw, "call-1").await;
    assert_eq!(reply.status, 200, "{:?}", reply.body);
    assert_eq!(&reply.body[..], events(3).concat());
    assert_eq!((a.requests(), b.requests()), (0, 1));
    gw.await_metric(&placements("b", "realtime", "retried"), 1.0)
        .await;
    gw.await_metric(&node_series("retries_total", "a"), 1.0)
        .await;
    // The call lives on b now, and a is passed over while its /health does not answer.
    assert_eq!(node_of(&gw, "call-1").await, "b");
    gw.await_metric(&node_series("ready", "a"), 0.0).await;
    assert_eq!(node_of(&gw, "call-2").await, "b");
    gw.await_metric(&outcome("realtime", "completed"), 1.0)
        .await;
}

/// A drain leaves the nodes' health as it is: a call's turn in flight whose own node fails goes to the other one, but
/// not to an engine that has stalled.
#[tokio::test]
async fn a_realtime_request_whose_node_fails_during_a_drain_goes_to_a_node_that_serves() {
    let canary = "[canary]\ninterval_s = 0.05\ntimeout_s = 1\ndegraded_after = 1";
    for serves in [true, false] {
        let scripts = [Script::broken(Vec::new()), Script::Json(ONE_TOKEN)];
        let (a, b, mut gw) = two_nodes_of(scripts, [UNBOUNDED; 2], canary, "").await;
        if !serves {
            b.engine.set_failing(true);
            gw.await_metric(&node_series("healthy", "b"), 0.0).await;
        }
        let held = spawn_chat(&gw.unix, &[("x-session-id", "call-1"), (GATE, "1")]);
        gw.await_metric(&in_flight("realtime"), 1.0).await;
        gw.shut_down();
        // Several checks of the nodes into the drain, the engine dies under the turn.
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert_eq!((a.requests(), b.requests()), (1, 0));
        b.engine.release(1);
        a.engine.release(1);
        let reply = soon(held).await.unwrap();
        if serves {
            assert_eq!(reply.status, 200, "{:?}", reply.body);
        } else {
            reply.error(502, "upstream_unavailable");
        }
        assert_eq!((a.requests(), b.requests()), (1, usize::from(serves)));
    }
}

#[tokio::test]
async fn a_realtime_stream_that_breaks_after_its_first_content_is_never_sent_again() {
    let scripts = [Script::broken(events(1)), Script::sse(events(3), 10)];
    let (_a, b, gw) = two_nodes_of(scripts, [UNBOUNDED; 2], "", "").await;
    assert_eq!(node_of(&gw, "call-1").await, "a");
    let stream = Stream::begin(&gw.unix, &[("x-session-id", "call-1")]).await;
    // The first content, then the error event, then an abort: never b's reply after a's.
    let ended = stream.finish().await;
    ended.cut(&events(1).concat(), "upstream_unavailable", 502);
    assert_eq!(b.requests(), 0);
    gw.await_metric(&outcome("realtime", "transport_error"), 1.0)
        .await;
    gw.assert_metrics(&[(&node_series("retries_total", "a"), 0.0)])
        .await;
}

#[tokio::test]
async fn ready_and_the_engines_metrics_name_the_nodes() {
    let scripts = [Script::Json("{}"), Script::Json("{}")];
    let keys = [UNBOUNDED, "roles = [\"background\"]"];
    let (_a, _b, gw) = two_nodes_of(scripts, keys, "", "").await;
    assert_eq!(get(&gw.tcp, "/ready", &[]).await.text(), "ready\n");
    let engine = async |query: &str| get(&gw.unix, &format!("/metrics/engine{query}"), &[]).await;
    assert_eq!(engine("?node=b").await.text(), ENGINE_METRICS);
    engine("").await.error(400, "node_required");
    assert_eq!(engine("?node=c").await.status, 404);
    // Each node's readiness, under its name.
    let metrics = gw.metrics().await;
    assert_metrics(
        &metrics,
        &[
            (&node_series("ready", "a"), 1.0),
            (&node_series("ready", "b"), 1.0),
        ],
    );
    assert!(
        !metrics.contains("\nflatshare_gateway_node_ready "),
        "{metrics}"
    );
    // b takes agents only: calls go to a, whatever b holds.
    for session in ["call-1", "call-2"] {
        assert_eq!(node_of(&gw, session).await, "a");
    }
    // /nodes needs the metrics key on the TCP listener, as /metrics does.
    assert_eq!(get(&gw.tcp, "/nodes", &[]).await.status, 401);
    let view = get(&gw.tcp, "/nodes", &[METRICS_AUTH]).await;
    assert_eq!(view.json()["nodes"][1]["roles"], json!(["background"]));
}
