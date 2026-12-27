//! An engine: its connection pool and whether its requests go to it ([`crate::upstream`]), and its state as inference
//! finds it ([`crate::canary`]). A gateway has one, or with `[[nodes]]` one for each node.

use std::sync::Arc;

use tokio::sync::Notify;

use crate::canary::{self, Health};
use crate::config::{EngineConfig, PrioritySignals, UpstreamAddr};
use crate::metrics::EngineSeries;
use crate::types::EngineState;
use crate::upstream::{Upstream, recover};

#[derive(Debug)]
pub(crate) struct Engine {
    pub upstream: Upstream,
    pub health: Health,
    /// Where its canary's priority goes, as every request's does.
    pub priority: PrioritySignals,
    /// Woken whenever its readiness or its state changes, so that its node is judged again at once.
    pub changed: Arc<Notify>,
}

impl Engine {
    /// The engine at `addr`, of the node `node` with `[[nodes]]`, and the task of its canary, if it has one.
    pub fn start(
        addr: UpstreamAddr,
        config: EngineConfig,
        series: EngineSeries,
        node: Option<Arc<str>>,
    ) -> Arc<Self> {
        let changed = Arc::new(Notify::new());
        let ready = series.ready.clone();
        let state = if config.canary.is_some() {
            EngineState::Warming
        } else {
            EngineState::Serving
        };
        let engine = Arc::new(Self {
            upstream: Upstream::new(addr, config.idle_timeout, ready, node.clone()),
            health: Health::new(state, series, Arc::clone(&changed), node),
            priority: config.priority,
            changed,
        });
        if let Some(canary) = config.canary {
            tokio::spawn(canary::run(Arc::downgrade(&engine), canary));
        }
        engine
    }

    /// A request found the engine broken (no connection, or one that ended before the response began): its
    /// `/health` is probed until it answers, unless a probe runs already ([`recover`]).
    pub fn found_broken(self: &Arc<Self>) {
        if self.upstream.start_recovery() {
            tokio::spawn(recover(Arc::downgrade(self)));
        }
    }
}
