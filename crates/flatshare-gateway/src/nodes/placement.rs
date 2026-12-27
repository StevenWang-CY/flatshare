//! The sessions placed on the nodes: each one's node, how many each node holds, and how many calls each node carries
//! for another.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use flatshare_proto::SloClass;
use prometheus_client::metrics::gauge::Gauge;

use crate::metrics::ByClass;
use crate::sessions::{Entry, Key, Sessions};

/// A session's placement. Its requests hold it until they end, so a request of a session placed again meanwhile ends
/// on the placement it started on.
#[derive(Debug)]
pub(crate) struct Session {
    pub node: usize,
    /// The class it was placed with.
    pub class: SloClass,
    pub trusted: bool,
    /// The node that a realtime session was moved from: what makes its new node cover for that one.
    pub moved_from: Option<usize>,
    placed: Instant,
    /// Its requests in flight, and those waiting on their node.
    requests: AtomicU32,
    /// When its last request ended, in nanoseconds after it was placed (0 before any did).
    idle_from: AtomicU64,
}

impl Session {
    pub fn new(
        node: usize,
        class: SloClass,
        trusted: bool,
        moved_from: Option<usize>,
        now: Instant,
    ) -> Arc<Self> {
        Arc::new(Self {
            node,
            class,
            trusted,
            moved_from: moved_from.filter(|from| class == SloClass::Realtime && *from != node),
            placed: now,
            requests: AtomicU32::new(0),
            idle_from: AtomicU64::new(0),
        })
    }

    /// One of its requests began.
    pub fn began(&self) {
        self.requests.fetch_add(1, Ordering::AcqRel);
    }

    /// One of its requests ended at `now`.
    pub fn ended(&self, now: Instant) {
        let after = u64::try_from(now.saturating_duration_since(self.placed).as_nanos());
        self.idle_from
            .fetch_max(after.unwrap_or(u64::MAX), Ordering::Release);
        self.requests.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Entry for Arc<Session> {
    fn trusted(&self) -> bool {
        self.trusted
    }

    /// Since its last request ended, or since it was placed.
    fn idle_since(&self) -> Option<Instant> {
        let idle = self.requests.load(Ordering::Acquire) == 0;
        idle.then(|| self.placed + Duration::from_nanos(self.idle_from.load(Ordering::Acquire)))
    }
}

/// The sessions placed on the nodes.
#[derive(Debug)]
pub(crate) struct Table {
    sessions: Sessions<Arc<Session>>,
    /// What each node holds, in the nodes' order.
    nodes: Vec<Load>,
}

/// The sessions placed on one node.
#[derive(Debug)]
struct Load {
    held: ByClass<u32>,
    gauges: ByClass<Gauge>,
    /// Those that were moved there from another node.
    moved_in: u32,
}

impl Table {
    /// An empty table for nodes whose session gauges are `gauges`, in order.
    pub fn new(gauges: impl IntoIterator<Item = ByClass<Gauge>>) -> Self {
        let load = |gauges| Load {
            held: [0; 3],
            gauges,
            moved_in: 0,
        };
        Self {
            sessions: Sessions::default(),
            nodes: gauges.into_iter().map(load).collect(),
        }
    }

    pub fn get(&self, key: &Key) -> Option<&Arc<Session>> {
        self.sessions.get(key)
    }

    /// Every placement, for a reload's successor.
    pub fn iter(&self) -> impl Iterator<Item = (&Key, &Arc<Session>)> {
        self.sessions.iter()
    }

    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    /// The sessions placed on `node`, by class.
    pub fn held(&self, node: usize) -> ByClass<u32> {
        self.nodes[node].held
    }

    /// The realtime sessions placed on `node`: what its `max_calls` bounds.
    pub fn calls(&self, node: usize) -> u32 {
        self.nodes[node].held[SloClass::Realtime as usize]
    }

    /// The agents' sessions placed on `node`, interactive and background: what its `max_agents` bounds.
    pub fn agents(&self, node: usize) -> u32 {
        let [_, interactive, background] = self.nodes[node].held;
        interactive + background
    }

    /// Whether `node` carries realtime sessions moved to it from another node.
    pub fn moved_in(&self, node: usize) -> bool {
        self.nodes[node].moved_in > 0
    }

    /// Places a session, in place of any placement it had. False when the table has no room for it.
    pub fn place(&mut self, key: Key, session: Arc<Session>) -> bool {
        self.forget(&key);
        let Ok(forgotten) = self.sessions.insert(key, Arc::clone(&session)) else {
            return false;
        };
        if let Some(idlest) = forgotten {
            self.count(&idlest, -1);
        }
        self.count(&session, 1);
        true
    }

    /// Ends the placement of `key`, if it has one, and returns it.
    pub fn forget(&mut self, key: &Key) -> Option<Arc<Session>> {
        let session = self.sessions.remove(key)?;
        self.count(&session, -1);
        Some(session)
    }

    /// Ends the placements of the sessions that went `idle` without a request, and returns when the next one will
    /// idle out.
    pub fn expire(&mut self, now: Instant, idle: Duration) -> Option<Instant> {
        let ended: Vec<Key> = self
            .sessions
            .iter()
            .filter(|(_, session)| session.idle_since().is_some_and(|at| now >= at + idle))
            .map(|(key, _)| key.clone())
            .collect();
        for key in ended {
            self.forget(&key);
        }
        self.sessions
            .iter()
            .filter_map(|(_, session)| Some(session.idle_since()? + idle))
            .min()
    }

    /// Counts a placement that began (1) or ended (-1) on its node.
    fn count(&mut self, session: &Session, change: i32) {
        let load = &mut self.nodes[session.node];
        let class = session.class as usize;
        load.held[class] = load.held[class].saturating_add_signed(change);
        load.gauges[class].set(i64::from(load.held[class]));
        if session.moved_from.is_some() {
            load.moved_in = load.moved_in.saturating_add_signed(change);
        }
    }
}

#[cfg(test)]
mod tests {
    use flatshare_proto::SessionId;

    use super::*;
    use crate::sessions::SESSIONS;

    fn key(id: &str) -> Key {
        Key {
            tenant: 0,
            session: SessionId::new(id).unwrap(),
        }
    }

    fn table(nodes: usize) -> Table {
        Table::new((0..nodes).map(|_| std::array::from_fn(|_| Gauge::default())))
    }

    /// A trusted tenant's session of `class` on `node`, moved there from `from`.
    fn session(node: usize, class: SloClass, from: Option<usize>, at: Instant) -> Arc<Session> {
        Session::new(node, class, true, from, at)
    }

    #[test]
    fn a_moved_call_counts_for_its_old_node_until_it_ends() {
        use SloClass::{Background, Realtime};
        let (mut table, now) = (table(2), Instant::now());
        table.place(key("call"), session(0, Realtime, None, now));
        assert_eq!((table.held(0), table.moved_in(0)), ([1, 0, 0], false));
        table.place(key("call"), session(1, Realtime, Some(0), now));
        assert_eq!((table.held(0), table.held(1)), ([0, 0, 0], [1, 0, 0]));
        assert!(table.moved_in(1));
        assert_eq!(table.nodes[1].gauges[0].get(), 1);
        table.forget(&key("call"));
        // An agent's session carries no call for another node, nor does a call placed back where it was.
        table.place(key("agent"), session(1, Background, Some(0), now));
        table.place(key("back"), session(1, Realtime, Some(1), now));
        assert_eq!((table.held(1), table.moved_in(1)), ([1, 0, 1], false));
    }

    #[test]
    fn a_session_idles_out_after_idle_without_a_request() {
        let (mut table, t0) = (table(1), Instant::now());
        let (idle, s) = (Duration::from_secs(60), Duration::from_secs);
        let agent = session(0, SloClass::Background, None, t0);
        agent.began();
        table.place(key("agent"), Arc::clone(&agent));
        // Busy, it never idles out.
        assert_eq!(table.expire(t0 + 2 * idle, idle), None);
        assert_eq!(table.len(), 1);
        agent.ended(t0 + s(10));
        assert_eq!(table.expire(t0 + s(20), idle), Some(t0 + s(70)));
        assert_eq!(table.expire(t0 + s(70), idle), None);
        assert_eq!((table.len(), table.held(0)), (0, [0; 3]));
    }

    #[test]
    fn a_placement_forgotten_for_a_new_one_no_longer_counts_on_its_node() {
        let (mut table, t0) = (table(2), Instant::now());
        for n in 0..SESSIONS {
            let at = t0 + Duration::from_millis(n as u64);
            let call = session(0, SloClass::Realtime, Some(1), at);
            assert!(table.place(key(&format!("s-{n}")), call));
        }
        assert!(table.place(key("new"), session(1, SloClass::Interactive, None, t0)));
        assert!(table.get(&key("s-0")).is_none());
        let held = SESSIONS as u32 - 1;
        assert_eq!((table.held(0), table.held(1)), ([held, 0, 0], [0, 1, 0]));
        assert_eq!(table.nodes[0].moved_in, held);
        // Every session busy: a new one is placed without being remembered.
        for (_, session) in table.iter() {
            session.began();
        }
        assert!(!table.place(key("newer"), session(1, SloClass::Interactive, None, t0)));
        assert_eq!(table.held(1), [0, 1, 0]);
    }
}
