//! The bounds on the work the gateway holds: inference requests in flight, in all, by class and by tenant, and the
//! bytes of the request bodies it buffers.
//!
//! A request takes its [`Permit`] once its tenant and class are known and before its body is read, and holds it, with
//! its body's bytes, to its end. One that finds a bound full is answered at once, so that a flood costs the gateway
//! neither memory nor a wait.
//!
//! While a reload's predecessor drains, the successor counts what the predecessor holds with its own
//! ([`crate::ledger`]), so that the bounds hold for the one engine both serve.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use flatshare_proto::SloClass;
use http::StatusCode;
use prometheus_client::metrics::gauge::Gauge;
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use crate::answer::Answer;
use crate::auth::{Tenant, Tenants};
use crate::metrics::ByClass;
use crate::types::Outcome;

/// What the requests past an intake hold, as the ledger spells it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Held {
    pub in_flight: usize,
    /// By class, strictest first.
    pub classes: ByClass<usize>,
    pub tenants: BTreeMap<String, usize>,
    pub body_bytes: usize,
}

/// Why the intake refused a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// The gateway handed its sockets to a successor.
    Draining,
    /// A `max_in_flight`: the gateway's, the class's or the tenant's.
    InFlight,
    Class,
    Tenant,
    /// `max_buffered_body_bytes`.
    BodyBytes,
}

/// The configured bounds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    pub in_flight: usize,
    pub classes: ByClass<usize>,
    pub body_bytes: usize,
}

/// The gauges of what the intake holds itself, and of the predecessor's requests it counts during a reload.
#[derive(Clone, Debug, Default)]
pub(crate) struct Gauges {
    pub in_flight: ByClass<Gauge>,
    pub body_bytes: Gauge,
    pub predecessor_in_flight: Gauge,
}

#[derive(Debug)]
pub(crate) struct Intake {
    limits: Limits,
    /// The tenants' names, by their index.
    tenants: Vec<Arc<str>>,
    state: Mutex<State>,
    /// Set when the gateway hands its sockets to a successor: it admits nothing more.
    closed: AtomicBool,
    /// Told of every change, for a successor that counts what the intake holds.
    changed: Arc<Notify>,
    gauges: Gauges,
}

/// What the intake's own requests hold, and what a predecessor's do.
#[derive(Debug)]
struct State {
    in_flight: usize,
    classes: ByClass<usize>,
    /// By tenant index.
    tenants: Vec<usize>,
    body_bytes: usize,
    predecessor: Held,
}

/// A request's place in the intake.
#[derive(Debug)]
pub(crate) struct Permit {
    intake: Arc<Intake>,
    tenant: usize,
    class: SloClass,
    pub body: BodyBytes,
}

/// The bytes that a body takes from the gateway's budget as it is read, given back when dropped.
#[derive(Debug)]
pub(crate) struct BodyBytes {
    intake: Arc<Intake>,
    taken: usize,
}

impl Intake {
    pub fn new(limits: Limits, tenants: &Tenants, changed: Arc<Notify>, gauges: Gauges) -> Self {
        let tenants: Vec<_> = tenants.all().iter().map(|t| Arc::clone(&t.name)).collect();
        Self {
            limits,
            state: Mutex::new(State {
                in_flight: 0,
                classes: [0; 3],
                tenants: vec![0; tenants.len()],
                body_bytes: 0,
                predecessor: Held::default(),
            }),
            tenants,
            closed: AtomicBool::new(false),
            changed,
            gauges,
        }
    }

    /// Takes a place for a request of `tenant` and `class`, or says which bound is full. It never waits.
    pub fn admit(self: &Arc<Self>, tenant: &Tenant, class: SloClass) -> Result<Permit, Refused> {
        if self.is_closed() {
            return Err(Refused::Draining);
        }
        let c = class as usize;
        let mut state = self.lock();
        let predecessor = &state.predecessor;
        let tenant_held = state.tenants[tenant.index]
            + predecessor.tenants.get(&*tenant.name).copied().unwrap_or(0);
        // The tenant's own bound first: a tenant over its share is told so (429) even when the gateway is full too.
        if tenant_held >= tenant.max_in_flight {
            return Err(Refused::Tenant);
        }
        if state.classes[c] + predecessor.classes[c] >= self.limits.classes[c] {
            return Err(Refused::Class);
        }
        if state.in_flight + predecessor.in_flight >= self.limits.in_flight {
            return Err(Refused::InFlight);
        }
        state.in_flight += 1;
        state.classes[c] += 1;
        state.tenants[tenant.index] += 1;
        drop(state);
        self.gauges.in_flight[c].inc();
        self.changed.notify_waiters();
        Ok(Permit {
            intake: Arc::clone(self),
            tenant: tenant.index,
            class,
            body: self.body(),
        })
    }

    /// A share of the bodies' budget that holds no bytes yet.
    pub fn body(self: &Arc<Self>) -> BodyBytes {
        BodyBytes {
            intake: Arc::clone(self),
            taken: 0,
        }
    }

    /// What the intake's requests hold, with what it counts of a predecessor's.
    pub fn held(&self) -> Held {
        let state = self.lock();
        let mut held = state.predecessor.clone();
        held.in_flight += state.in_flight;
        held.body_bytes += state.body_bytes;
        for (counted, own) in held.classes.iter_mut().zip(state.classes) {
            *counted += own;
        }
        for (name, &own) in self.tenants.iter().zip(&state.tenants) {
            if own > 0 {
                *held.tenants.entry(name.to_string()).or_default() += own;
            }
        }
        held
    }

    /// What a predecessor holds now, counted with the intake's own until it exits.
    pub fn set_predecessor(&self, held: Held) {
        let gauge = &self.gauges.predecessor_in_flight;
        gauge.set(gauged(held.in_flight));
        self.lock().predecessor = held;
        self.changed.notify_waiters();
    }

    /// Admits nothing more: a successor admits every request from now on.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.changed.notify_waiters();
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// The answer to a request of `tenant` and `class` that was refused.
    pub fn answer(&self, refused: Refused, tenant: &Tenant, class: SloClass) -> Answer {
        let limits = &self.limits;
        let (code, outcome, message) = match refused {
            Refused::Draining => (
                "draining",
                Outcome::Drained,
                "the gateway handed its sockets to a successor and admits nothing more; send the request again"
                    .into(),
            ),
            Refused::InFlight => (
                "in_flight_limit",
                Outcome::RefusedInFlight,
                format!(
                    "the gateway has {} requests in flight (max_in_flight); send the request again",
                    limits.in_flight
                ),
            ),
            Refused::Class => (
                "class_in_flight_limit",
                Outcome::RefusedClass,
                format!(
                    "the gateway has {} {class} requests in flight (classes.{class}.max_in_flight); send the request \
                     again",
                    limits.classes[class as usize]
                ),
            ),
            Refused::Tenant => (
                "tenant_in_flight_limit",
                Outcome::RefusedTenant,
                format!(
                    "tenant {} has {} requests in flight (tenants.{}.max_in_flight)",
                    tenant.name, tenant.max_in_flight, tenant.name
                ),
            ),
            Refused::BodyBytes => (
                "body_budget_exhausted",
                Outcome::RefusedBodyBytes,
                format!(
                    "the gateway holds {} bytes of request bodies (max_buffered_body_bytes); send the request again",
                    limits.body_bytes
                ),
            ),
        };
        let mut answer = Answer::unavailable(code, outcome, message);
        if refused == Refused::Tenant {
            answer.status = StatusCode::TOO_MANY_REQUESTS;
        }
        answer
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A count as a gauge takes it.
fn gauged(count: usize) -> i64 {
    i64::try_from(count).unwrap_or(i64::MAX)
}

impl BodyBytes {
    /// Takes `bytes` more, unless the bodies held would then pass the budget.
    pub fn take(&mut self, bytes: usize) -> Result<(), Refused> {
        if bytes == 0 {
            return Ok(());
        }
        let intake = &self.intake;
        let mut state = intake.lock();
        let held = state.body_bytes + state.predecessor.body_bytes;
        if held.saturating_add(bytes) > intake.limits.body_bytes {
            return Err(Refused::BodyBytes);
        }
        state.body_bytes += bytes;
        drop(state);
        self.taken += bytes;
        intake.gauges.body_bytes.inc_by(gauged(bytes));
        intake.changed.notify_waiters();
        Ok(())
    }

    /// The bytes taken so far.
    pub fn taken(&self) -> usize {
        self.taken
    }
}

impl Drop for BodyBytes {
    fn drop(&mut self) {
        if self.taken > 0 {
            let intake = &self.intake;
            intake.lock().body_bytes -= self.taken;
            intake.gauges.body_bytes.dec_by(gauged(self.taken));
            intake.changed.notify_waiters();
        }
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let intake = &self.intake;
        let c = self.class as usize;
        let mut state = intake.lock();
        state.in_flight -= 1;
        state.classes[c] -= 1;
        state.tenants[self.tenant] -= 1;
        drop(state);
        intake.gauges.in_flight[c].dec();
        intake.changed.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, CacheSaltSecret};

    fn intake(limits: Limits, tenants: &[(&str, usize)]) -> (Arc<Intake>, Tenants) {
        let tenants: Vec<config::TenantConfig> = tenants
            .iter()
            .map(|&(name, max_in_flight)| config::TenantConfig {
                name: name.into(),
                keys_sha256: Vec::new(),
                trusted: false,
                allow_class_header: false,
                default_class: SloClass::Background,
                max_class: SloClass::Realtime,
                max_in_flight,
            })
            .collect();
        let tenants = Tenants::new(&tenants, &CacheSaltSecret([0; 32]));
        let intake = Intake::new(limits, &tenants, Arc::default(), Gauges::default());
        (Arc::new(intake), tenants)
    }

    const LIMITS: Limits = Limits {
        in_flight: 4,
        classes: [2, 4, 3],
        body_bytes: 100,
    };

    #[test]
    fn each_bound_refuses_at_once_and_a_permit_frees_its_place() {
        use SloClass::*;
        let (intake, tenants) = intake(LIMITS, &[("a", 2), ("b", 4)]);
        let [a, b] = [&tenants.all()[0], &tenants.all()[1]];
        let first = intake.admit(a, Background).unwrap();
        let _second = intake.admit(a, Background).unwrap();
        // Tenant a holds its two; b may go on, until the class holds its three.
        assert_eq!(intake.admit(a, Realtime).unwrap_err(), Refused::Tenant);
        let _third = intake.admit(b, Background).unwrap();
        assert_eq!(intake.admit(b, Background).unwrap_err(), Refused::Class);
        // The gateway holds four at most.
        let _fourth = intake.admit(b, Realtime).unwrap();
        assert_eq!(intake.admit(b, Interactive).unwrap_err(), Refused::InFlight);
        drop(first);
        let _again = intake.admit(a, Background).unwrap();
        let held = intake.held();
        assert_eq!((held.in_flight, held.classes), (4, [1, 0, 3]));
        assert_eq!(held.tenants.get("a"), Some(&2));
    }

    #[test]
    fn bodies_take_their_bytes_from_one_budget() {
        let (intake, tenants) = intake(LIMITS, &[("a", 4)]);
        let a = &tenants.all()[0];
        let mut one = intake.admit(a, SloClass::Background).unwrap();
        let mut two = intake.admit(a, SloClass::Background).unwrap();
        one.body.take(60).unwrap();
        assert_eq!(two.body.take(41).unwrap_err(), Refused::BodyBytes);
        two.body.take(40).unwrap();
        assert_eq!(intake.held().body_bytes, 100);
        drop(one);
        two.body.take(60).unwrap();
        assert_eq!((two.body.taken(), intake.held().body_bytes), (100, 100));
        // A batch of events takes from the same budget, without a place among the requests.
        let mut events = intake.body();
        assert_eq!(events.take(1).unwrap_err(), Refused::BodyBytes);
        drop(two);
        events.take(100).unwrap();
        assert_eq!(
            intake.held(),
            Held {
                body_bytes: 100,
                ..Held::default()
            }
        );
    }

    #[test]
    fn a_predecessors_requests_count_until_it_is_gone() {
        let (intake, tenants) = intake(LIMITS, &[("a", 3)]);
        let a = &tenants.all()[0];
        let predecessor = Held {
            in_flight: 3,
            classes: [0, 0, 3],
            tenants: BTreeMap::from([("a".to_owned(), 2), ("gone".to_owned(), 1)]),
            body_bytes: 90,
        };
        intake.set_predecessor(predecessor.clone());
        assert_eq!(
            intake.admit(a, SloClass::Background).unwrap_err(),
            Refused::Class
        );
        let mut realtime = intake.admit(a, SloClass::Realtime).unwrap();
        // The tenant's two there and one here; the gateway's three there and one here.
        assert_eq!(
            intake.admit(a, SloClass::Interactive).unwrap_err(),
            Refused::Tenant
        );
        assert_eq!(realtime.body.take(11).unwrap_err(), Refused::BodyBytes);
        realtime.body.take(10).unwrap();
        // A successor of this gateway counts both.
        let held = intake.held();
        assert_eq!(
            (held.in_flight, held.classes, held.body_bytes),
            (4, [1, 0, 3], 100)
        );
        assert_eq!(held.tenants.get("a"), Some(&3));
        intake.set_predecessor(Held::default());
        assert!(intake.admit(a, SloClass::Background).is_ok());
        assert!(intake.admit(a, SloClass::Background).is_ok());
    }

    #[test]
    fn a_closed_intake_admits_nothing() {
        let (intake, tenants) = intake(LIMITS, &[("a", 3)]);
        intake.close();
        assert!(intake.is_closed());
        assert_eq!(
            intake
                .admit(&tenants.all()[0], SloClass::Realtime)
                .unwrap_err(),
            Refused::Draining
        );
    }
}
