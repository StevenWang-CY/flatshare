//! The series of a gateway with `[[nodes]]`, in place of the one engine's: each node's engine under the same names
//! with a `node` label, and the nodes' health, sessions, requests and placements.

use std::sync::Arc;

use flatshare_proto::SloClass;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::registry::Registry;

use crate::metrics::{
    ByClass, CANARY_RESULTS, EngineSeries, by_class_and, latency, register, register_seconds,
};
use crate::types::{EngineState, labels};

/// What a node's health is made of: its engine (serving and ready), its STT and its TTS server (answering `/health`).
pub(crate) const COMPONENTS: [&str; 3] = ["engine", "stt", "tts"];

labels! {
    /// Why a session was placed.
    pub(crate) enum Reason {
        /// It had no node: a new session, or one that idled out.
        New = "new",
        /// Its node no longer kept it.
        Moved = "moved",
        /// Its node failed before its request's first content, and the request was sent again on another.
        Retried = "retried",
    }
}

labels! {
    /// Why a session found no node.
    pub(crate) enum Unplaced {
        /// No available node takes the session's class.
        NoNode = "no_node",
        /// Every available node that takes realtime sessions has `max_calls` of them.
        NoCallSlot = "no_call_slot",
        /// Every available node that takes agents' sessions has `max_agents` of them.
        NoAgentSlot = "no_agent_slot",
        /// Every session that the table holds has a request in flight (`POST /v1/sessions` alone).
        Full = "table_full",
    }
}

/// The nodes' series.
#[derive(Debug)]
pub(crate) struct Metrics {
    /// Each node's, in the configuration's order.
    pub nodes: Vec<Series>,
    refused: ByClass<[Counter; Unplaced::LABELS.len()]>,
}

/// One node's series.
#[derive(Clone, Debug)]
pub(crate) struct Series {
    pub engine: EngineSeries,
    /// 1 while the node is healthy.
    pub healthy: Gauge,
    /// Each component's last check, in [`COMPONENTS`] order.
    pub components: [Gauge; COMPONENTS.len()],
    /// The sessions placed on it, and its requests in flight.
    pub sessions: ByClass<Gauge>,
    pub in_flight: ByClass<Gauge>,
    /// 1 while it covers.
    pub covering: Gauge,
    /// 1 while it drains.
    pub draining: Gauge,
    /// Its requests that wait for the failover's bound.
    pub waiting: Gauge,
    /// By [`Reason`].
    pub placements: ByClass<[Counter; Reason::LABELS.len()]>,
    /// The realtime requests sent again on another node after this one failed.
    pub retries: Counter,
}

type NodeFamily<M> = Family<Vec<(&'static str, Arc<str>)>, M>;

impl Metrics {
    /// Registers the families in `r`, in the order of the exposition, with every series of the nodes `names`.
    pub fn new(r: &mut Registry, names: &[Arc<str>]) -> Self {
        let ready = register(
            r,
            "node_ready",
            "Whether each node's engine is ready (1), or a request found it broken and its /health has not \
             answered since (0), while the node takes no requests",
        );
        let engine_state = register(
            r,
            "engine_state",
            "Each node's engine's state as inference finds it, 1 for the current one: warming until an inference \
             succeeds, serving, degraded after the canary failed degraded_after times in a row, drained once the \
             gateway drains",
        );
        let canary = register(
            r,
            "canary_probes",
            "Inference canaries by node and result: a one-token generation the gateway sends a node's engine when \
             nothing succeeded on it within its interval",
        );
        let canary_seconds = register_seconds(
            r,
            "canary",
            "Time an inference canary took, to its answer's end or its failure, by node",
            NodeFamily::new_with_constructor(latency as fn() -> _),
        );
        let healthy = register(
            r,
            "node_healthy",
            "Whether each node is healthy (1): its engine serving and ready and its speech servers answering, \
             unhealthy_after failed checks in a row making it unhealthy and healthy_after passed ones healthy again",
        );
        let components = register(
            r,
            "node_component_healthy",
            "Each node component's last check: the engine (serving and ready), the STT and the TTS server \
             (answering /health)",
        );
        let sessions = register(
            r,
            "node_sessions",
            "The sessions placed on each node, by the class they were placed with",
        );
        let in_flight = register(
            r,
            "node_in_flight",
            "Inference requests in flight on each node, by class",
        );
        let covering = register(
            r,
            "node_covering",
            "Whether each node covers (1), which holds its interactive and background requests to \
             failover_background_max_in_flight: it carries realtime sessions moved to it from another node, until they \
             end, or, with calls set to fill, any call on a realtime node after the first",
        );
        let draining = register(
            r,
            "node_draining",
            "Whether each node drains (1), as its draining key sets it: it takes no new session, keeps its calls \
             until they end, and its agents' sessions move by their next request",
        );
        let waiting = register(
            r,
            "node_failover_waiting",
            "Interactive and background requests waiting on each node for the failover's bound",
        );
        let placements = register(
            r,
            "placements",
            "Sessions placed, by node, class and reason: new (no node yet, or idled out), moved (its node was not \
             available) or retried (its request sent again here after its node failed before the first content)",
        );
        let refused = by_class_and(
            &register(
                r,
                "placements_refused",
                "Sessions no node took, by class and reason: no_node (no available node of its role), no_call_slot \
                 (every available realtime node at max_calls), no_agent_slot (every available background node at \
                 max_agents) or table_full",
            ),
            "reason",
            Unplaced::LABELS,
        );
        let retries = register(
            r,
            "node_retries",
            "Realtime requests sent again on another node after this node failed before their first content",
        );
        let classes = SloClass::ALL.map(SloClass::as_str);
        let nodes = names
            .iter()
            .map(|node| Series {
                engine: EngineSeries {
                    ready: of(node, &ready, &[]),
                    state: EngineState::LABELS
                        .map(|state| of(node, &engine_state, &[("state", state)])),
                    canary: CANARY_RESULTS.map(|result| of(node, &canary, &[("result", result)])),
                    canary_seconds: of(node, &canary_seconds, &[]),
                },
                healthy: of(node, &healthy, &[]),
                components: COMPONENTS
                    .map(|component| of(node, &components, &[("component", component)])),
                sessions: classes.map(|class| of(node, &sessions, &[("class", class)])),
                in_flight: classes.map(|class| of(node, &in_flight, &[("class", class)])),
                covering: of(node, &covering, &[]),
                draining: of(node, &draining, &[]),
                waiting: of(node, &waiting, &[]),
                placements: classes.map(|class| {
                    Reason::LABELS.map(|reason| {
                        of(node, &placements, &[("class", class), ("reason", reason)])
                    })
                }),
                retries: of(node, &retries, &[]),
            })
            .collect();
        Self { nodes, refused }
    }

    /// Counts a session of `class` that found no node.
    pub fn refused(&self, class: SloClass, unplaced: Unplaced) {
        self.refused[class as usize][unplaced as usize].inc();
    }
}

/// The series of `node` in a family, by its labels after the node's.
fn of<M: Clone>(
    node: &Arc<str>,
    family: &NodeFamily<M>,
    others: &[(&'static str, &'static str)],
) -> M {
    let mut labels = vec![("node", Arc::clone(node))];
    labels.extend(
        others
            .iter()
            .map(|(label, value)| (*label, Arc::from(*value))),
    );
    family.get_or_create_owned(&labels)
}
