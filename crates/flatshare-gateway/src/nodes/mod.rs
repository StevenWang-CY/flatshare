//! Several GPU nodes behind one gateway (`[[nodes]]`). The README's Nodes section describes what they guarantee; here:
//!
//! - [`node`]: a node, its engine and speech servers, and its health as a whole pipeline;
//! - [`placement`]: the sessions placed on the nodes. A session stays on its node until it idles out, its tenant ends
//!   it, or the node no longer keeps it, and then its next request moves it;
//! - this module: which node a session goes to ([`Nodes::request`], [`Nodes::session`]), the one retry of a realtime
//!   request whose node failed before its first content ([`Nodes::retry`]), and the bound on the agents' requests
//!   beside calls that a node carries for another ([`Nodes::hold`]);
//! - [`handover`]: the placements and verdicts a reload hands on.

pub(crate) mod handover;
pub(crate) mod metrics;
pub(crate) mod node;
mod placement;

use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use flatshare_proto::{EventKind, LifecycleEvent, SloClass};
use prometheus_client::registry::Registry;
use tokio::sync::Notify;

use crate::answer::Answer;
use crate::auth::Tenant;
use crate::config::{CallPlacement, EngineConfig, NodeConfig, Placement};
use crate::deadline::{Deadlines, Phase};
use crate::drain::Cut;
use crate::engine::Engine;
use crate::metrics::GaugeGuard;
use crate::sessions::{Key, SESSIONS};
use crate::types::Outcome;
use crate::util::expire;

pub(crate) use metrics::Unplaced;
use metrics::{Metrics, Reason};
use node::Node;
use placement::{Session, Table};

/// The roles a node may take, with a class that needs each.
const ROLES: [(&str, SloClass); 2] = [
    ("realtime", SloClass::Realtime),
    ("background", SloClass::Background),
];

/// The nodes and the sessions placed on them.
#[derive(Debug)]
pub(crate) struct Nodes {
    pub list: Vec<Arc<Node>>,
    table: Mutex<Table>,
    config: Placement,
    metrics: Metrics,
    /// The first node with the realtime role, in the configuration's order: with `calls = "fill"` the one whose own
    /// calls never make it cover.
    first_realtime: Option<usize>,
    /// Woken whenever a node may have stopped covering and when an agent's request ends: what the requests that a
    /// covering node holds back wait on.
    changed: Notify,
    /// Set when the gateway hands its sockets to a successor or stops: a request it would hold back is refused.
    closed: OnceLock<Closing>,
}

/// What asks for a place on a node: a request, or `POST /v1/sessions`.
#[derive(Clone, Debug)]
pub(crate) struct Asked {
    /// Its session; `None` for one the gateway minted, which no later request names.
    pub session: Option<Key>,
    pub class: SloClass,
    /// Whether its tenant is trusted.
    pub trusted: bool,
}

/// A request's place on its node, from its placement to its end: dropping it ends the request there.
#[derive(Debug)]
pub(crate) struct Placed {
    nodes: Arc<Nodes>,
    pub node: Arc<Node>,
    asked: Asked,
    /// Its session's placement, when the table remembers it.
    session: Option<Arc<Session>>,
    /// Whether it counts among its node's requests in flight: from [`Nodes::hold`] on.
    started: bool,
}

impl Drop for Placed {
    fn drop(&mut self) {
        if let Some(session) = &self.session {
            session.ended(Instant::now());
        }
        if self.started {
            self.node.ended(self.asked.class);
            if self.asked.class != SloClass::Realtime {
                self.node.free_agent_place();
                self.nodes.changed.notify_waiters();
            }
        }
    }
}

/// Why a gateway holds no request back any more ([`Nodes::close`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Closing {
    /// It handed its sockets to a successor, which places from then on.
    HandedOver,
    /// It stops, and no gateway serves after it.
    Stopping,
}

impl Closing {
    /// The answer to a request that a covering node held back when the gateway closed.
    fn answer(self) -> Answer {
        let message = match self {
            Self::HandedOver => {
                "the gateway handed its sockets to a successor before a node took the request; send it again"
            }
            Self::Stopping => {
                "the gateway is stopping, and a node covering for a failed one had held the request back; send it again"
            }
        };
        Answer::unavailable("draining", Outcome::Drained, message)
    }
}

impl Unplaced {
    /// The answer to a request or a session of `class` that no node takes.
    pub fn answer(self, class: SloClass) -> Answer {
        let (code, message) = match self {
            Self::NoNode => (
                "no_healthy_node",
                format!("no healthy node takes {class} sessions; ask again"),
            ),
            Self::NoCallSlot => (
                "no_call_slot",
                "every healthy realtime node has max_calls calls: the call does not fit the nodes that serve".into(),
            ),
            Self::NoAgentSlot => (
                "no_agent_slot",
                "every healthy background node has max_agents agents' sessions: the session does not fit the nodes \
                 that serve"
                    .into(),
            ),
            Self::Full => (
                "placement_full",
                format!("each of the {SESSIONS} sessions placed has a request in flight"),
            ),
        };
        Answer::unavailable(code, Outcome::NotReady, message)
    }
}

impl Nodes {
    /// The nodes of `config`, their metric families in `registry`, and the task that ends idle sessions' placements.
    pub fn start(
        config: &[NodeConfig],
        placement: Placement,
        engine: EngineConfig,
        registry: &mut Registry,
    ) -> Arc<Self> {
        let names: Vec<Arc<str>> = config
            .iter()
            .map(|node| node.name.as_str().into())
            .collect();
        let metrics = Metrics::new(registry, &names);
        let list: Vec<Arc<Node>> = std::iter::zip(config, &metrics.nodes)
            .enumerate()
            .map(|(index, (node, series))| {
                Node::start(index, node, placement, engine, series.clone())
            })
            .collect();
        for node in list.iter().filter(|node| node.config.draining) {
            tracing::warn!(
                node = &*node.name,
                "the node drains: it takes no new session, keeps its calls until they end, and its agents' sessions \
                 move by their next request"
            );
        }
        for (role, class) in ROLES {
            if !list.iter().any(|n| n.takes(class) && !n.config.draining) {
                tracing::warn!(
                    role,
                    "every node with the {role} role drains: no new {role} session can be placed"
                );
            }
        }
        let gauges = metrics.nodes.iter().map(|series| series.sessions.clone());
        let nodes = Arc::new(Self {
            table: Mutex::new(Table::new(gauges)),
            config: placement,
            first_realtime: list.iter().position(|node| node.config.realtime),
            list,
            metrics,
            changed: Notify::new(),
            closed: OnceLock::new(),
        });
        let idle = placement.idle;
        tokio::spawn(expire(Arc::downgrade(&nodes), idle, move |nodes, now| {
            let next = nodes.table().expire(now, idle);
            nodes.table_changed();
            next
        }));
        nodes
    }

    pub fn named(&self, name: &str) -> Option<&Arc<Node>> {
        self.list.iter().find(|node| &*node.name == name)
    }

    /// An available node's engine for a request without a session, such as a model list: the first in the
    /// configuration's order that does not drain, or else the first.
    pub fn any(&self) -> Option<&Arc<Engine>> {
        let available = self.list.iter().filter(|node| node.available());
        let first = available.min_by_key(|node| node.config.draining)?;
        Some(&first.engine)
    }

    /// `GET /ready`'s answer: whether an available node that does not drain takes every role, or the role that none
    /// does.
    pub fn ready(&self) -> Result<(), &'static str> {
        for (role, class) in ROLES {
            if !self.list.iter().any(|node| node.takes_new(class)) {
                return Err(role);
            }
        }
        Ok(())
    }

    /// Drains every engine: their states become `drained`.
    pub fn drain(&self) {
        for node in &self.list {
            node.engine.health.drain();
        }
    }

    /// Places a request: on its session's node while that node keeps it, otherwise on the node chosen for it, which
    /// its session keeps if it is named.
    pub fn request(self: &Arc<Self>, asked: Asked) -> Result<Placed, Unplaced> {
        let mut table = self.table();
        let from = match self.kept(&table, &asked) {
            Ok(session) => {
                // Under the table's lock, so that the expiry cannot end the placement meanwhile.
                session.began();
                return Ok(self.place_of(asked, session.node, Some(session)));
            }
            Err(from) => from,
        };
        let (node, session) = self.place(&mut table, &asked, from, None)?;
        if let Some(session) = &session {
            session.began();
        }
        drop(table);
        self.placed(&asked, node, from, false);
        Ok(self.place_of(asked, node, session))
    }

    /// `POST /v1/sessions`: the session's node, placed now if it has none or its node does not keep it.
    pub fn session(&self, asked: &Asked) -> Result<&Arc<Node>, Unplaced> {
        let mut table = self.table();
        let from = match self.kept(&table, asked) {
            Ok(session) => return Ok(&self.list[session.node]),
            Err(from) => from,
        };
        let (node, session) = self.place(&mut table, asked, from, None)?;
        drop(table);
        if session.is_none() {
            self.metrics.refused(asked.class, Unplaced::Full);
            return Err(Unplaced::Full);
        }
        self.placed(asked, node, from, false);
        Ok(&self.list[node])
    }

    /// Sends a realtime request whose node failed before its first content to another available node, where its
    /// session moves.
    pub fn retry(self: &Arc<Self>, failed: &Placed) -> Result<Placed, Unplaced> {
        let from = Some(failed.node.index);
        let mut table = self.table();
        let (node, session) = self.place(&mut table, &failed.asked, from, from)?;
        if let Some(session) = &session {
            session.began();
        }
        drop(table);
        failed.node.series.retries.inc();
        self.placed(&failed.asked, node, from, true);
        let mut placed = self.place_of(failed.asked.clone(), node, session);
        placed.start();
        Ok(placed)
    }

    fn place_of(
        self: &Arc<Self>,
        asked: Asked,
        node: usize,
        session: Option<Arc<Session>>,
    ) -> Placed {
        Placed {
            nodes: Arc::clone(self),
            node: Arc::clone(&self.list[node]),
            asked,
            session,
            started: false,
        }
    }

    /// The session's placement, if its node keeps it, or else the node it leaves, if it had one.
    fn kept(&self, table: &Table, asked: &Asked) -> Result<Arc<Session>, Option<usize>> {
        let session = asked.session.as_ref().and_then(|key| table.get(key));
        match session {
            Some(session) if self.list[session.node].keeps(session.class) => {
                Ok(Arc::clone(session))
            }
            lost => Err(lost.map(|session| session.node)),
        }
    }

    /// Chooses a node other than `exclude`, and places the session on it, which leaves `from`. The placement is `None`
    /// for a session that is not named, or that the table has no room for.
    fn place(
        &self,
        table: &mut Table,
        asked: &Asked,
        from: Option<usize>,
        exclude: Option<usize>,
    ) -> Result<(usize, Option<Arc<Session>>), Unplaced> {
        let node = self
            .choose(table, asked, exclude)
            .inspect_err(|unplaced| self.metrics.refused(asked.class, *unplaced))?;
        let session = asked.session.as_ref().and_then(|key| {
            let session = Session::new(node, asked.class, asked.trusted, from, Instant::now());
            table
                .place(key.clone(), Arc::clone(&session))
                .then_some(session)
        });
        Ok((node, session))
    }

    /// The node a new session goes to: of the available nodes with its class's role that do not drain, and not
    /// `exclude`,
    /// - for a call, among those with a free call slot, the one with the fewest calls, then the fewest requests in
    ///   flight (`calls = "spread"`), or the first (`"fill"`);
    /// - for an agent's session, among those with a free agent slot, one that does not cover, then the one with the
    ///   fewest agents' sessions, then the fewest requests in flight. A request that names no session takes no agent
    ///   slot, so a node that counts them takes it only while it holds no call.
    ///
    /// Ties go to the earlier node.
    fn choose(
        &self,
        table: &Table,
        asked: &Asked,
        exclude: Option<usize>,
    ) -> Result<usize, Unplaced> {
        let mut candidates = self
            .list
            .iter()
            .filter(|node| Some(node.index) != exclude && node.takes_new(asked.class))
            .peekable();
        if candidates.peek().is_none() {
            return Err(Unplaced::NoNode);
        }
        let calls = |node: &Node| table.calls(node.index) as usize;
        let agents = |node: &Node| table.agents(node.index) as usize;
        let chosen = if asked.class == SloClass::Realtime {
            let mut free = candidates.filter(|node| calls(node) < node.config.max_calls);
            match self.config.calls {
                CallPlacement::Spread => free.min_by_key(|node| (calls(node), node.in_flight())),
                CallPlacement::Fill => free.next(),
            }
            .ok_or(Unplaced::NoCallSlot)?
        } else {
            let named = asked.session.is_some();
            candidates
                .filter(|node| {
                    let free = |max| agents(node) < max && (named || calls(node) == 0);
                    node.config.max_agents.is_none_or(free)
                })
                .min_by_key(|node| {
                    let covers = self.covers(table, node.index);
                    (covers, agents(node), node.in_flight())
                })
                .ok_or(Unplaced::NoAgentSlot)?
        };
        Ok(chosen.index)
    }

    /// Counts a session's placement on `node`, and logs its move from `from`, after the table was let go.
    fn placed(&self, asked: &Asked, node: usize, from: Option<usize>, retried: bool) {
        let to = &self.list[node];
        let reason = match from {
            _ if retried => Reason::Retried,
            Some(_) => Reason::Moved,
            None => Reason::New,
        };
        to.series.placements[asked.class as usize][reason as usize].inc();
        if let Some(from) = from {
            let session = asked.session.as_ref().map(|key| key.session.as_str());
            let (from, to, class) = (&self.list[from], &*to.name, asked.class.as_str());
            if retried {
                tracing::warn!(
                    session,
                    from = &*from.name,
                    to,
                    "a realtime request is sent again on another node: its node failed before its first content"
                );
            } else if from.available() {
                tracing::info!(
                    session,
                    from = &*from.name,
                    to,
                    class,
                    "an agent's session moves to another node: its node drains"
                );
            } else {
                tracing::info!(
                    session,
                    from = &*from.name,
                    to,
                    class,
                    "a session moves to another node: its node is not available"
                );
            }
        }
        self.table_changed();
    }

    /// Counts a request in flight on its node, once the node takes it. A node that covers holds its interactive and
    /// background requests back while `failover_background_max_in_flight` of them are in flight there, at most until
    /// their deadline or the drain's cut, and not once the gateway closed ([`Nodes::close`]). Returns how long the
    /// request waited.
    pub async fn hold(
        &self,
        placed: &mut Placed,
        deadlines: &Deadlines,
        cut: &mut Cut,
    ) -> Result<Duration, Answer> {
        if placed.asked.class == SloClass::Realtime {
            placed.start();
            return Ok(Duration::ZERO);
        }
        let arrived = Instant::now();
        let (deadline, timeout) = deadlines.queue(arrived);
        let mut waiting: Option<GaugeGuard> = None;
        loop {
            // Enabled before the check, so that a change between the two wakes the wait.
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let limit = if self.covers(&self.table(), placed.node.index) {
                u32::try_from(self.config.failover_background_max_in_flight).unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            if placed.node.take_agent_place(limit) {
                placed.start();
                return Ok(arrived.elapsed());
            }
            if let Some(&why) = self.closed.get() {
                return Err(why.answer());
            }
            if waiting.is_none() {
                waiting = Some(GaugeGuard::new(&placed.node.series.waiting));
                tracing::debug!(
                    node = &*placed.node.name,
                    "an agent's request waits: the node covers, carrying calls moved to it or a warm spare's"
                );
            }
            tokio::select! {
                biased;
                () = cut.passed() => return Err(cut.answer()),
                () = tokio::time::sleep_until(deadline.into()) => {
                    return Err(deadlines.answer(Phase::Queue, timeout));
                }
                () = &mut changed => {}
            }
        }
    }

    /// Holds no request back any more: one that waits in [`Nodes::hold`], or would from now on, is refused. One that
    /// its node can take still goes. The first close's reason stands.
    pub fn close(&self, why: Closing) {
        let _ = self.closed.set(why);
        self.changed.notify_waiters();
    }

    /// Whether `node` covers: it carries calls moved to it from another node, whether or not that one is available
    /// again; or, with `calls = "fill"`, any call on a realtime node after the first, a warm spare that took it only
    /// because the nodes before it were full or not available.
    fn covers(&self, table: &Table, node: usize) -> bool {
        let spare = self.config.calls == CallPlacement::Fill
            && self.list[node].config.realtime
            && Some(node) != self.first_realtime
            && table.calls(node) > 0;
        table.moved_in(node) || spare
    }

    /// Ends the placements of the sessions that `tenant`'s `session_closed` events close.
    pub fn closed(&self, tenant: &Tenant, events: &[LifecycleEvent]) {
        for event in events {
            if matches!(event.kind, EventKind::SessionClosed) {
                self.end(&Key::new(tenant, &event.session_id));
            }
        }
    }

    /// Ends a session's placement, and returns the node it was on, if it had one.
    pub fn end(&self, key: &Key) -> Option<&Arc<Node>> {
        let ended = self.table().forget(key)?;
        self.table_changed();
        Some(&self.list[ended.node])
    }

    /// Shows whether each node covers, and wakes the requests held back: after each change of the table.
    fn table_changed(&self) {
        let table = self.table();
        for node in &self.list {
            let covers = self.covers(&table, node.index);
            node.series.covering.set(i64::from(covers));
        }
        drop(table);
        self.changed.notify_waiters();
    }

    /// `GET /nodes`' body.
    pub fn describe(&self) -> serde_json::Value {
        let table = self.table();
        let nodes = self.list.iter().map(|node| {
            let covers = self.covers(&table, node.index);
            node.describe(table.held(node.index), covers)
        });
        serde_json::json!({
            "nodes": nodes.collect::<Vec<_>>(),
            "sessions": table.len(),
            "placement": {
                "calls": self.config.calls,
                "failover_background_max_in_flight": self.config.failover_background_max_in_flight,
            },
        })
    }

    fn table(&self) -> MutexGuard<'_, Table> {
        self.table.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Placed {
    /// Counts the request among its node's in flight.
    fn start(&mut self) {
        self.node.began(self.asked.class);
        self.started = true;
    }
}

#[cfg(test)]
mod tests {
    use SloClass::{Background, Interactive, Realtime};
    use flatshare_proto::SessionId;

    use super::handover::{Handed, HandedNode, HandedSession};
    use super::node::Verdict;
    use super::*;
    use crate::auth::Tenants;
    use crate::config::{CacheSaltSecret, ClassConfig, TenantConfig, UpstreamAddr};
    use crate::drain::Drain;

    fn tenants(names: &[&str]) -> Tenants {
        let config: Vec<TenantConfig> = names
            .iter()
            .map(|name| TenantConfig {
                name: (*name).to_owned(),
                keys_sha256: Vec::new(),
                trusted: true,
                allow_class_header: false,
                default_class: Realtime,
                max_class: Realtime,
                max_in_flight: 8,
            })
            .collect();
        Tenants::new(&config, &CacheSaltSecret([0; 32]))
    }

    /// A node with both roles, two call slots and no bound on its agents.
    fn node(name: &str) -> NodeConfig {
        NodeConfig {
            name: name.to_owned(),
            upstream: UpstreamAddr::Unix(format!("/nonexistent/{name}.sock").into()),
            realtime: true,
            background: true,
            max_calls: 2,
            max_agents: None,
            stt: None,
            tts: None,
            draining: false,
        }
    }

    fn bounded(name: &str, max_agents: usize) -> NodeConfig {
        NodeConfig {
            max_agents: Some(max_agents),
            ..node(name)
        }
    }

    /// Nodes that no check has judged. Their checks are rare, so that the engines nobody serves are not judged during
    /// a test.
    fn unjudged(config: &[NodeConfig], calls: CallPlacement) -> Arc<Nodes> {
        let placement = Placement {
            health_interval: Duration::from_secs(3600),
            calls,
            ..Placement::default()
        };
        let engine = EngineConfig {
            idle_timeout: Duration::from_secs(4),
            priority: Default::default(),
            canary: None,
        };
        Nodes::start(config, placement, engine, &mut Registry::default())
    }

    /// Nodes that are healthy and available.
    fn nodes(config: &[NodeConfig], calls: CallPlacement) -> Arc<Nodes> {
        let nodes = unjudged(config, calls);
        for node in &nodes.list {
            node.judge([true; 3], &nodes.config);
        }
        nodes
    }

    fn spread(config: &[NodeConfig]) -> Arc<Nodes> {
        nodes(config, CallPlacement::Spread)
    }

    /// Judges node `index` by failed checks of its engine until it is unhealthy.
    fn fail(nodes: &Nodes, index: usize) {
        for _ in 0..nodes.config.unhealthy_after.get() {
            nodes.list[index].judge([false, true, true], &nodes.config);
        }
        assert!(!nodes.list[index].available());
    }

    /// Judges node `index` by passed checks until it is healthy again.
    fn recover(nodes: &Nodes, index: usize) {
        for _ in 0..nodes.config.healthy_after.get() {
            nodes.list[index].judge([true; 3], &nodes.config);
        }
        assert!(nodes.list[index].available());
    }

    /// The `session_closed` event of the session `id`, posted by its tenant, the first.
    fn close(nodes: &Nodes, id: &str) {
        let event: LifecycleEvent = serde_json::from_value(serde_json::json!({
            "event_id": format!("close-{id}"),
            "session_id": id,
            "at_ms": 1,
            "source": "voice-worker",
            "type": "session_closed",
        }))
        .unwrap();
        nodes.closed(&tenants(&["voice"]).all()[0], &[event]);
    }

    fn asked(id: &str, class: SloClass) -> Asked {
        Asked {
            session: Some(Key {
                tenant: 0,
                session: SessionId::new(id).unwrap(),
            }),
            class,
            trusted: true,
        }
    }

    /// A request of `class` that names no session.
    fn unnamed(class: SloClass) -> Asked {
        Asked {
            session: None,
            class,
            trusted: true,
        }
    }

    /// The node that a request of the session `id` is placed on; the request ends at once.
    fn place(nodes: &Arc<Nodes>, id: &str, class: SloClass) -> Result<String, Unplaced> {
        let placed = nodes.request(asked(id, class))?;
        Ok(placed.node.name.to_string())
    }

    /// Where `count` new sessions, `{prefix}-1` on, are placed one after another, their nodes' names joined.
    fn place_new(nodes: &Arc<Nodes>, prefix: &str, count: usize, class: SloClass) -> String {
        (1..=count)
            .map(|i| place(nodes, &format!("{prefix}-{i}"), class).unwrap())
            .collect()
    }

    /// Has `request`'s node take it, or hold it back.
    async fn hold(nodes: &Nodes, request: &mut Placed) -> Result<Duration, Answer> {
        let class = request.asked.class;
        let deadlines = Deadlines::new(class, &ClassConfig::defaults(class), Instant::now());
        let mut cut = Drain::new(Duration::ZERO).cut_for(Some(class));
        nodes.hold(request, &deadlines, &mut cut).await
    }

    fn covers(nodes: &Nodes, node: usize) -> bool {
        nodes.covers(&nodes.table(), node)
    }

    fn agents(nodes: &Nodes) -> Vec<u32> {
        let table = nodes.table();
        nodes.list.iter().map(|n| table.agents(n.index)).collect()
    }

    /// The sessions placed on a node because they moved there.
    fn moves(nodes: &Nodes, node: usize, class: SloClass) -> u64 {
        nodes.list[node].series.placements[class as usize][Reason::Moved as usize].get()
    }

    #[tokio::test]
    async fn calls_fill_the_nodes_in_order_with_fill_and_spread_over_them_by_default() {
        let both = [node("a"), node("b")];
        // fill: the first node until its two call slots are taken, and only then the next.
        let fill = nodes(&both, CallPlacement::Fill);
        assert_eq!(place_new(&fill, "call", 4, Realtime), "aabb");
        // spread, the default: the fewest calls first, the earlier node on a tie.
        let spread = nodes(&both, Placement::default().calls);
        assert_eq!(place_new(&spread, "call", 4, Realtime), "abab");
        for nodes in [&fill, &spread] {
            let refused = place(nodes, "call-5", Realtime);
            assert_eq!(refused, Err(Unplaced::NoCallSlot));
        }
        // Agents' sessions spread where no node covers; with fill b, a spare that carries calls, covers.
        assert_eq!(place_new(&spread, "agent", 3, Background), "aba");
        assert_eq!(place_new(&fill, "agent", 3, Background), "aaa");
    }

    #[tokio::test]
    async fn an_agents_session_goes_only_to_a_node_with_a_free_agent_slot() {
        let nodes = spread(&[bounded("a", 2), node("b")]);
        // The fewest agents' sessions first: a, b, a, b. a then holds its two, so every one after goes to b.
        assert_eq!(place_new(&nodes, "agent", 6, Background), "ababbb");
        assert_eq!(agents(&nodes), [2, 4]);
        // A placed session keeps its node, and the bound is the agents' alone: a call still takes a's call slots.
        assert_eq!(place(&nodes, "agent-1", Background).unwrap(), "a");
        assert_eq!(place(&nodes, "call-1", Realtime).unwrap(), "a");
        // GET /nodes shows each node's bound, none as null.
        let view = nodes.describe();
        assert_eq!(view["nodes"][0]["max_agents"], 2);
        assert_eq!(
            view["nodes"][1].get("max_agents"),
            Some(&serde_json::Value::Null)
        );
    }

    #[tokio::test]
    async fn an_agents_session_that_finds_no_free_slot_is_not_placed() {
        let nodes = spread(&[bounded("a", 1), bounded("b", 2)]);
        // Interactive and background sessions count together.
        assert_eq!(place(&nodes, "agent-1", Interactive).unwrap(), "a");
        assert_eq!(place(&nodes, "agent-2", Background).unwrap(), "b");
        assert_eq!(place(&nodes, "agent-3", Interactive).unwrap(), "b");
        for class in [Interactive, Background] {
            let refused = place(&nodes, "agent-4", class);
            assert_eq!(refused, Err(Unplaced::NoAgentSlot));
            // A request that names no session takes no slot, but finds none either.
            let refused = nodes.request(unnamed(class)).err();
            assert_eq!(refused, Some(Unplaced::NoAgentSlot));
        }
        // With no available node of the role at all, the cause is another.
        fail(&nodes, 0);
        fail(&nodes, 1);
        let refused = place(&nodes, "agent-4", Background);
        assert_eq!(refused, Err(Unplaced::NoNode));
    }

    #[tokio::test]
    async fn an_agents_session_frees_its_slot_as_it_ends_or_moves_or_idles_out() {
        let nodes = spread(&[bounded("a", 1), bounded("b", 1)]);
        assert_eq!(place_new(&nodes, "agent", 2, Background), "ab");
        fail(&nodes, 0);
        // agent-1's node is not available, and b holds its one session: agent-1 keeps its old placement until a
        // request of it is placed.
        let refused = place(&nodes, "agent-1", Background);
        assert_eq!(
            (refused, agents(&nodes)),
            (Err(Unplaced::NoAgentSlot), vec![1, 1])
        );
        // b's session ends: agent-1's next request moves it there, counted.
        close(&nodes, "agent-2");
        assert_eq!(place(&nodes, "agent-1", Background).unwrap(), "b");
        assert_eq!(
            (agents(&nodes), moves(&nodes, 1, Background)),
            (vec![0, 1], 1)
        );
        // idle_s after its last request ended, its slot is free again.
        let idle = nodes.config.idle;
        nodes.table().expire(Instant::now() + idle, idle);
        assert_eq!(place(&nodes, "agent-3", Background).unwrap(), "b");
    }

    #[tokio::test]
    async fn an_agents_request_that_names_no_session_keeps_off_a_bounded_node_while_it_carries_calls()
     {
        let nodes = nodes(&[bounded("a", 4), bounded("b", 12)], CallPlacement::Fill);
        assert_eq!(place_new(&nodes, "call", 2, Realtime), "aa");
        // a has a free agent slot, whose bound cannot count these: none runs beside its calls.
        let mut held = Vec::new();
        for _ in 0..10 {
            let mut request = nodes.request(unnamed(Background)).unwrap();
            hold(&nodes, &mut request).await.unwrap();
            held.push(request);
        }
        assert!(held.iter().all(|placed| &*placed.node.name == "b"));
        assert_eq!(
            (nodes.list[0].in_flight(), nodes.list[1].in_flight()),
            (0, 10)
        );
        // With b not available, such a request finds no agent slot.
        fail(&nodes, 1);
        let refused = nodes.request(unnamed(Interactive)).err();
        assert_eq!(refused, Some(Unplaced::NoAgentSlot));
        // Once a carries no call it takes them again, below its bound.
        close(&nodes, "call-1");
        close(&nodes, "call-2");
        let request = nodes.request(unnamed(Background)).unwrap();
        assert_eq!(&*request.node.name, "a");
    }

    #[tokio::test]
    async fn a_node_covers_while_it_carries_calls_moved_to_it_after_their_node_recovers() {
        let nodes = spread(&[node("a"), node("b")]);
        assert_eq!(place_new(&nodes, "call", 2, Realtime), "ab");
        // Its own calls never make a node cover, nor does the other's failure while no call moves.
        fail(&nodes, 0);
        assert!(!covers(&nodes, 0) && !covers(&nodes, 1));
        assert_eq!(place(&nodes, "call-1", Realtime).unwrap(), "b");
        assert!(covers(&nodes, 1));
        // a is available again, and b carries the moved call still: it covers until that call ends, not its own.
        recover(&nodes, 0);
        close(&nodes, "call-2");
        assert!(covers(&nodes, 1));
        close(&nodes, "call-1");
        assert!(!covers(&nodes, 1));
        // The same for a moved call that idles out.
        assert_eq!(place(&nodes, "call-3", Realtime).unwrap(), "a");
        fail(&nodes, 0);
        assert_eq!(place(&nodes, "call-3", Realtime).unwrap(), "b");
        assert!(covers(&nodes, 1));
        let idle = nodes.config.idle;
        nodes.table().expire(Instant::now() + idle, idle);
        assert!(!covers(&nodes, 1));
    }

    #[tokio::test]
    async fn with_fill_a_spare_covers_while_it_carries_any_call_and_the_first_node_never_does() {
        // g takes no calls, so a is the first realtime node.
        let agents_only = NodeConfig {
            realtime: false,
            ..node("g")
        };
        let config = [agents_only, node("a"), node("b")];
        let nodes = nodes(&config, CallPlacement::Fill);
        // A new call while a is not available goes to b, which covers though no call moved there.
        fail(&nodes, 1);
        assert_eq!(place(&nodes, "call-1", Realtime).unwrap(), "b");
        assert!(covers(&nodes, 2) && !nodes.table().moved_in(2));
        // a recovers and takes the next calls, and b covers until its own call ends.
        recover(&nodes, 1);
        assert_eq!(place(&nodes, "call-2", Realtime).unwrap(), "a");
        assert_eq!(place(&nodes, "call-1", Realtime).unwrap(), "b");
        assert!(covers(&nodes, 2));
        close(&nodes, "call-1");
        assert!(!covers(&nodes, 2));
        // a is full, so the next call is b's: b covers again, and a does not. New agents go to the nodes that do not.
        assert_eq!(place_new(&nodes, "more", 2, Realtime), "ab");
        assert_eq!([0, 1, 2].map(|n| covers(&nodes, n)), [false, false, true]);
        assert_eq!(place_new(&nodes, "agent", 4, Background), "gaga");
    }

    #[tokio::test]
    async fn a_request_a_covering_node_holds_back_is_refused_once_the_gateway_closed() {
        let nodes = nodes(&[node("a"), node("b")], CallPlacement::Fill);
        fail(&nodes, 0);
        assert_eq!(place(&nodes, "call-1", Realtime).unwrap(), "b");
        // An interactive request, which the drain's cut never ends, its deadline two minutes away.
        let mut request = nodes.request(unnamed(Interactive)).unwrap();
        let held = hold(&nodes, &mut request);
        tokio::pin!(held);
        let waits = tokio::time::timeout(Duration::from_millis(50), &mut held).await;
        assert!(waits.is_err(), "b holds it back");
        nodes.close(Closing::HandedOver);
        let closed = Err(Closing::HandedOver.answer());
        let refused = tokio::time::timeout(Duration::from_secs(1), held).await;
        assert_eq!(refused.expect("refused at once"), closed);
        // So is a request that would wait from then on; a call, which no node holds back, still goes.
        let mut next = nodes.request(unnamed(Background)).unwrap();
        assert_eq!(hold(&nodes, &mut next).await, closed);
        let mut call = nodes.request(asked("call-1", Realtime)).unwrap();
        assert!(hold(&nodes, &mut call).await.is_ok());
    }

    #[tokio::test]
    async fn a_draining_node_keeps_its_calls_moves_its_agents_and_takes_nothing_new() {
        // Before the reload: a call and an agent's session on a.
        let before = spread(&[node("a"), node("b")]);
        assert_eq!(place(&before, "call-1", Realtime).unwrap(), "a");
        assert_eq!(place(&before, "agent-1", Background).unwrap(), "a");
        let tenants = tenants(&["voice"]);
        // The reload's successor drains a, and takes the placements handed over.
        let drains = NodeConfig {
            draining: true,
            ..node("a")
        };
        let after = spread(&[drains, node("b")]);
        after.take_over(&before.hand_over(&tenants), &tenants);
        assert_eq!(after.list[0].series.draining.get(), 1);
        // The call keeps a, by its requests and by POST /v1/sessions; a new call goes to b.
        assert_eq!(place(&after, "call-1", Realtime).unwrap(), "a");
        let node = after.session(&asked("call-1", Realtime)).unwrap();
        assert_eq!(&*node.name, "a");
        assert_eq!(place(&after, "call-2", Realtime).unwrap(), "b");
        // The agent's session moves by its next request, counted, and a new one goes to b.
        assert_eq!(place(&after, "agent-1", Background).unwrap(), "b");
        assert_eq!(moves(&after, 1, Background), 1);
        assert_eq!(place(&after, "agent-2", Background).unwrap(), "b");
        // b alone answers for the roles, and a request without a session goes to b's engine.
        assert_eq!(after.ready(), Ok(()));
        assert!(Arc::ptr_eq(after.any().unwrap(), &after.list[1].engine));
        // GET /nodes: a drains, and is drained once its call ends.
        let a = || after.describe()["nodes"][0].clone();
        assert_eq!(
            (&a()["draining"], &a()["drained"]),
            (&true.into(), &false.into())
        );
        assert_eq!(a()["sessions"]["realtime"], 1);
        close(&after, "call-1");
        assert_eq!(a()["drained"], true);
    }

    #[tokio::test]
    async fn a_role_whose_every_node_drains_is_not_ready_and_takes_no_new_session() {
        let drains = NodeConfig {
            draining: true,
            ..node("a")
        };
        let agents_only = NodeConfig {
            realtime: false,
            ..node("b")
        };
        let nodes = spread(&[drains, agents_only]);
        assert_eq!(nodes.ready(), Err("realtime"));
        assert_eq!(place(&nodes, "call-1", Realtime), Err(Unplaced::NoNode));
        assert_eq!(place(&nodes, "agent-1", Background).unwrap(), "b");
    }

    #[tokio::test]
    async fn a_successor_takes_the_placements_it_can_and_the_verdicts_of_nodes_it_has_not_judged() {
        let session = |tenant: &str, id: &str, node: &str, from: Option<&str>| HandedSession {
            tenant: tenant.into(),
            session: SessionId::new(id).unwrap(),
            node: node.into(),
            class: Realtime,
            trusted: true,
            moved_from: from.map(Into::into),
        };
        let healthy = |name: &str| HandedNode {
            name: name.into(),
            verdict: Verdict::Healthy,
        };
        let handed = Handed {
            nodes: ["a", "b", "c"].map(healthy).into(),
            sessions: vec![
                session("voice", "call-1", "b", Some("a")),
                // A node or a tenant the successor's configuration no longer has.
                session("voice", "call-2", "c", None),
                session("bench", "call-3", "a", None),
            ],
        };
        let successor = unjudged(&[node("a"), node("b")], CallPlacement::Spread);
        // b is judged already, by the successor's own checks.
        fail(&successor, 1);
        let tenants = tenants(&["voice"]);
        successor.take_over(&handed, &tenants);
        let back = successor.hand_over(&tenants);
        let verdicts: Vec<Verdict> = back.nodes.iter().map(|node| node.verdict).collect();
        assert_eq!(verdicts, [Verdict::Healthy, Verdict::Unhealthy]);
        assert_eq!(back.sessions, [session("voice", "call-1", "b", Some("a"))]);
        // The call holds one of b's call slots, and b covers while it carries the call moved from a.
        assert_eq!(successor.table().held(1), [1, 0, 0]);
        assert!(covers(&successor, 1));
    }
}
