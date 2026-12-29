//! The state every listener's routes share ([`Shared`]), and each listener's own ([`App`]).

use std::sync::{Arc, OnceLock};

use flatshare_proto::LifecycleEvent;
use prometheus_client::registry::Registry;
use tokio::sync::{Notify, watch};

use crate::auth::{Tenant, Tenants};
use crate::config::{Config, Upstreams};
use crate::drain::Drain;
use crate::engine::Engine;
use crate::events::Events;
use crate::harness::Admission;
use crate::intake::{Intake, Limits};
use crate::ledger::Load;
use crate::metrics::{self, EngineSeries, Metrics};
use crate::nodes::{Closing, Nodes};
use crate::upstream::LocalEngine;

/// What the gateway sends its requests to.
#[derive(Debug)]
pub(crate) enum Engines {
    One(Arc<Engine>),
    Nodes(Arc<Nodes>),
}

#[derive(Debug)]
pub(crate) struct Shared {
    /// Identifies this instance across its listeners, never across a reload.
    pub instance: String,
    /// A talk's URL has one engine for the lifetime of this instance.
    pub local: OnceLock<LocalEngine>,
    pub config: Config,
    pub tenants: Tenants,
    pub engines: Engines,
    pub intake: Arc<Intake>,
    /// The evaluation's admission point, with an `[admission]` policy.
    pub admission: Option<Arc<Admission>>,
    /// Told of every change to what the intake and the admission point hold, for a successor's ledger.
    pub changed: Arc<Notify>,
    /// How many successors with a channel to the ledger have yet to be told that the gateway is closed.
    pub untold: watch::Sender<usize>,
    pub events: Events,
    pub drain: Drain,
    pub metrics: Arc<Metrics>,
    pub registry: Arc<Registry>,
}

impl Shared {
    /// Everything `config` describes but its listeners, with the tasks that watch its engines and sessions.
    pub fn new(config: Config) -> Self {
        // The metric families are registered in the order of the exposition.
        let mut registry = metrics::registry();
        let metrics = Arc::new(Metrics::new(&mut registry));
        let changed = Arc::new(Notify::new());
        let admission = config.admission.as_ref().map(|admission| {
            let changed = Arc::clone(&changed);
            Admission::new(admission, config.max_queued, changed, &mut registry)
        });
        let engines = match &config.upstreams {
            Upstreams::One(addr) => {
                let series = EngineSeries::new(&mut registry);
                Engines::One(Engine::start(addr.clone(), config.engine, series, None))
            }
            Upstreams::Nodes(nodes, placement) => {
                let nodes = Nodes::start(nodes, *placement, config.engine, &mut registry);
                Engines::Nodes(nodes)
            }
        };
        let tenants = Tenants::new(&config.tenants, &config.cache_salt_secret);
        let limits = Limits {
            in_flight: config.max_in_flight,
            classes: config.classes.each_ref().map(|class| class.max_in_flight),
            body_bytes: config.max_buffered_body_bytes,
        };
        let gauges = metrics.intake.clone();
        let intake = Intake::new(limits, &tenants, Arc::clone(&changed), gauges);
        Self {
            instance: crate::util::random_hex(),
            local: OnceLock::new(),
            tenants,
            engines,
            intake: Arc::new(intake),
            admission,
            changed,
            untold: watch::Sender::new(0),
            events: Events::new(config.event_dedup_capacity, config.event_dedup_ttl),
            drain: Drain::new(config.background_drain),
            metrics,
            registry: Arc::new(registry),
            config,
        }
    }

    /// The nodes, with `[[nodes]]`.
    pub fn nodes(&self) -> Option<&Arc<Nodes>> {
        match &self.engines {
            Engines::Nodes(nodes) => Some(nodes),
            Engines::One(_) => None,
        }
    }

    /// What the gateway holds on its engine, with what it counts of a predecessor's: a line of the ledger.
    pub fn load(&self) -> Load {
        let closed = self.intake.is_closed();
        Load {
            intake: self.intake.held(),
            admission: self.admission.as_ref().map(|admission| admission.held()),
            closed,
            nodes: self
                .nodes()
                .filter(|_| closed)
                .map(|nodes| nodes.hand_over(&self.tenants)),
        }
    }

    /// What a reload's predecessor holds now, counted with the gateway's own until it exits.
    pub fn set_predecessor(&self, load: &Load) {
        self.intake.set_predecessor(load.intake.clone());
        if let Some(admission) = &self.admission {
            admission.set_predecessor(load.admitted());
        }
        if let (Some(nodes), Some(handed)) = (self.nodes(), &load.nodes) {
            nodes.take_over(handed, &self.tenants);
        }
    }

    /// Admits nothing more: a successor serves the sockets. The waiting requests get 503, and the requests already
    /// admitted run on.
    pub fn close(&self) {
        self.intake.close();
        if let Some(admission) = &self.admission {
            admission.close();
        }
        if let Some(nodes) = self.nodes() {
            nodes.close(Closing::HandedOver);
        }
    }

    /// New lifecycle events of `tenant`'s sessions, in the order they were accepted.
    pub fn lifecycle(&self, tenant: &Tenant, events: &[LifecycleEvent]) {
        if let Some(admission) = &self.admission {
            admission.events(tenant, events);
        }
        if let Some(nodes) = self.nodes() {
            nodes.closed(tenant, events);
        }
    }
}

/// The state of one listener's routes.
#[derive(Clone, Debug)]
pub(crate) struct App {
    pub shared: Arc<Shared>,
    /// The tenant of requests on this listener that carry no known API key.
    pub listener_tenant: Option<usize>,
    /// Whether the listener is a Unix socket, which its file mode keeps from other users of the host.
    pub private: bool,
    /// The request came through the instance-specific prefix.
    pub paired: bool,
}
