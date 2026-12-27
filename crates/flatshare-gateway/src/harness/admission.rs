//! The admission point, between resolving a request and sending it upstream. `flatshare_core::admission` decides
//! whether a request goes upstream now, waits or is refused, and which admitted requests give way to it; this module
//! carries the decisions out.
//!
//! A held request learns what was decided for it on a watch channel, so waiting never polls. It owns a [`Ticket`] from
//! its arrival to the end of its response, and dropping the ticket is leaving: a client that goes away while it waits,
//! or before its response ends, frees its place at once.
//!
//! Across a reload one admission point owns the admissions. The predecessor's closes as it hands its sockets over
//! ([`Admission::close`]), and the successor's counts what the predecessor still holds with its own, until it exits
//! ([`Admission::set_predecessor`]).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use flatshare_core::admission::{
    self, Action, Arrival, Deferral, Estimate, Held, Policy, QueueFull, RequestId, SessionUsage,
    estimate_tokens,
};
use flatshare_proto::{LifecycleEvent, SessionId, SloClass};
use prometheus_client::registry::Registry;
use tokio::sync::{Notify, watch};

use super::config::AdmissionConfig;
use super::metrics::{LifecycleMetrics, Metrics, Refusal};
use super::realtime::Realtime;
use crate::answer::Answer;
use crate::auth::Tenant;
use crate::deadline::{Deadlines, Phase};
use crate::drain::Cut;
use crate::sessions::{Entry, Key, Sessions};
use crate::util::expire;

/// The gateway's admission point.
#[derive(Debug)]
pub(crate) struct Admission {
    state: Mutex<State>,
    policy: Policy,
    /// How long a request may wait.
    max_wait: Duration,
    metrics: Metrics,
    /// Under the lifecycle policy.
    lifecycle: Option<LifecycleMetrics>,
    /// Told of every change, for a successor that counts what this point holds ([`crate::ledger`]).
    changed: Arc<Notify>,
}

#[derive(Debug)]
struct State {
    core: admission::Admission,
    /// Where each held request learns what was decided for it.
    signals: HashMap<RequestId, watch::Sender<Signal>>,
    /// What each session's last background request used, from which its next one's tokens are estimated.
    usages: Sessions<LastUsage>,
    /// Under the lifecycle policy, the realtime sessions' turns.
    realtime: Option<Realtime>,
    /// Set as the gateway hands its sockets to a successor: nothing more is admitted.
    closed: bool,
}

#[derive(Debug)]
struct LastUsage {
    trusted: bool,
    at: Instant,
    usage: SessionUsage,
}

impl Entry for LastUsage {
    fn trusted(&self) -> bool {
        self.trusted
    }

    fn idle_since(&self) -> Option<Instant> {
        Some(self.at)
    }
}

/// What a request was last told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Signal {
    Waiting,
    Admitted,
    /// Shed to make room, after it was admitted: it is no longer held, and its response must fail.
    Shed,
    /// Refused as it waited, because the admission point closed: it is no longer held.
    Closed,
}

impl Admission {
    /// The admission point, its metric families in `registry`, and under the lifecycle policy the task that ends the
    /// phases of the sessions' turns as they time out.
    pub fn new(
        config: &AdmissionConfig,
        max_queued: usize,
        changed: Arc<Notify>,
        registry: &mut Registry,
    ) -> Arc<Self> {
        let metrics = Metrics::new(registry);
        let (lifecycle, realtime) = match config.policy {
            Policy::Lifecycle(policy) => {
                let metrics = LifecycleMetrics::new(registry);
                let realtime =
                    Realtime::new(policy.headroom, config.state_timeout, metrics.clone());
                (Some(metrics), Some(realtime))
            }
            _ => (None, None),
        };
        let admission = Arc::new(Self {
            state: Mutex::new(State {
                core: admission::Admission::new(config.policy, config.queue_limit, max_queued),
                signals: HashMap::new(),
                usages: Sessions::default(),
                realtime,
                closed: false,
            }),
            policy: config.policy,
            max_wait: config.max_wait,
            metrics,
            lifecycle,
            changed,
        });
        if admission.lifecycle.is_some() {
            let expired = |admission: &Self, now| {
                admission.update(|state| state.realtime.as_mut()?.expire(now))
            };
            tokio::spawn(expire(
                Arc::downgrade(&admission),
                config.state_timeout,
                expired,
            ));
        }
        admission
    }

    /// Takes a request through the admission point, where it waits until it is admitted, at most until its deadline,
    /// and a background one until the drain's cut. Returns its ticket; `None` for a class the policy does not hold,
    /// which goes upstream at once.
    pub async fn admit(
        self: &Arc<Self>,
        tenant: &Tenant,
        class: SloClass,
        session: &SessionId,
        body_bytes: usize,
        deadlines: &Deadlines,
        cut: &mut Cut,
    ) -> Result<Option<Ticket>, Answer> {
        let (deadline, timeout) = deadlines.queue(Instant::now());
        tokio::select! {
            biased;
            () = cut.passed() => Err(cut.answer()),
            () = tokio::time::sleep_until(deadline.into()) => Err(deadlines.answer(Phase::Queue, timeout)),
            admitted = self.arrive(tenant, class, session, body_bytes) => {
                admitted.map_err(|refusal| refusal.answer(class))
            }
        }
    }

    async fn arrive(
        self: &Arc<Self>,
        tenant: &Tenant,
        class: SloClass,
        session: &SessionId,
        body_bytes: usize,
    ) -> Result<Option<Ticket>, Refusal> {
        if !self.policy.holds(class) {
            self.metrics.admitted(class, Duration::ZERO);
            return Ok(None);
        }
        // A background request's session matters where the policy counts tokens, and a realtime one's where it follows
        // turns.
        let remembered = match class {
            SloClass::Background => !matches!(
                self.policy,
                Policy::StaticCap { .. } | Policy::FlowControl { .. }
            ),
            SloClass::Realtime => self.lifecycle.is_some(),
            SloClass::Interactive => false,
        };
        let session = remembered.then(|| Key::new(tenant, session));
        let body_bytes = body_bytes as u64;
        // Made before the lock is taken. Most requests are admitted at once.
        let (sender, signal) = watch::channel(Signal::Admitted);
        let (arrival, tokens) = self
            .update(|state| state.arrive(class, session.as_ref(), tenant, body_bytes, sender))
            .inspect_err(|refusal| self.metrics.refused(class, *refusal))?;
        if let (Some(reason), Some(lifecycle)) = (arrival.deferred, &self.lifecycle) {
            lifecycle.deferred[reason as usize].inc();
        }
        if let (Some(_), Some(lifecycle)) = (arrival.reply_cap, &self.lifecycle) {
            lifecycle.degraded.inc();
        }
        let mut ticket = Ticket {
            admission: Arc::clone(self),
            id: arrival.id,
            class,
            signal,
            tokens,
            session,
            trusted: tenant.trusted,
            body_bytes,
            waited: Duration::ZERO,
            deferred: arrival.deferred,
            aged: false,
            reply_cap: arrival.reply_cap,
            prompt_tokens: None,
        };
        let queued = Instant::now();
        ticket.wait().await?;
        ticket.waited = queued.elapsed();
        self.metrics.admitted(class, ticket.waited);
        if let (Some(reason), Some(lifecycle)) = (ticket.deferred, &self.lifecycle) {
            lifecycle.deferral[reason as usize].observe(ticket.waited.as_secs_f64());
        }
        Ok(Some(ticket))
    }

    /// Lifecycle events of `tenant`'s sessions that the gateway accepted, in the order it received them.
    pub fn events<'a>(
        &self,
        tenant: &Tenant,
        events: impl IntoIterator<Item = &'a LifecycleEvent>,
    ) {
        if self.lifecycle.is_none() {
            return;
        }
        self.update(|state| {
            let now = Instant::now();
            for event in events {
                if let Some(realtime) = &mut state.realtime {
                    let key = Key::new(tenant, &event.session_id);
                    realtime.event(&key, tenant.trusted, &event.kind, now);
                }
            }
        });
    }

    /// The policy; `Debug` shows its parameters.
    pub fn policy(&self) -> Policy {
        self.policy
    }

    /// Admits nothing more, and refuses every waiting request: the gateway handed its sockets to a successor, which
    /// owns the admissions from now on. The admitted requests stay until they end.
    pub fn close(&self) {
        self.update(|state| {
            state.closed = true;
            for id in state.core.close() {
                state.dismiss(id, Signal::Closed);
            }
        });
    }

    /// What this point holds on the engine, with what it counts of a predecessor's.
    pub fn held(&self) -> Held {
        self.lock().core.held()
    }

    /// What a reload's predecessor holds now, counted with this point's own until it exits.
    pub fn set_predecessor(&self, held: Held) {
        self.update(|state| {
            let actions = state.core.set_elsewhere(held);
            state.apply(actions);
        });
    }

    /// Changes the state, and carries out and tells of what follows from it.
    fn update<T>(&self, change: impl FnOnce(&mut State) -> T) -> T {
        let mut state = self.lock();
        let changed = change(&mut state);
        state.settle();
        drop(state);
        self.changed.notify_waiters();
        changed
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl State {
    /// A request arrives: what the core decided for it, and its estimated tokens. `signal` says that it is admitted
    /// until this says otherwise.
    fn arrive(
        &mut self,
        class: SloClass,
        session: Option<&Key>,
        tenant: &Tenant,
        body_bytes: u64,
        signal: watch::Sender<Signal>,
    ) -> Result<(Arrival, u64), Refusal> {
        if self.closed {
            return Err(Refusal::Draining);
        }
        let estimate = match session {
            Some(key) if class == SloClass::Background => {
                estimate_tokens(body_bytes, self.usages.get(key).map(|last| last.usage))
            }
            _ => Estimate::default(),
        };
        let arrived = self.core.arrive(class, estimate);
        let mut arrival = arrived.map_err(|full| match full {
            QueueFull::Class => Refusal::QueueFull,
            QueueFull::Total => Refusal::Queued,
        })?;
        if !arrival.admitted {
            signal.send_replace(Signal::Waiting);
        }
        self.signals.insert(arrival.id, signal);
        self.apply(std::mem::take(&mut arrival.actions));
        if let (Some(key), SloClass::Realtime, Some(realtime)) =
            (session, class, &mut self.realtime)
        {
            realtime.request_started(key, tenant.trusted, Instant::now());
        }
        Ok((arrival, estimate.tokens))
    }

    /// Tells each request what the core decided for it.
    fn apply(&mut self, actions: Vec<Action>) {
        for action in actions {
            match action {
                Action::Admit(id) => self.signal(id, Signal::Admitted),
                Action::Preempt(id) => self.signal(id, Signal::Waiting),
                Action::Shed(id) => self.dismiss(id, Signal::Shed),
            }
        }
    }

    fn signal(&self, id: RequestId, signal: Signal) {
        if let Some(sender) = self.signals.get(&id) {
            sender.send_replace(signal);
        }
    }

    /// Tells a request that it is no longer held.
    fn dismiss(&mut self, id: RequestId, signal: Signal) {
        if let Some(sender) = self.signals.remove(&id) {
            sender.send_replace(signal);
        }
    }

    /// A request leaves, which may admit others; nothing if it is no longer held. Returns its signal, for the caller
    /// to drop once it has let go of the lock.
    fn leave(&mut self, id: RequestId) -> Option<watch::Sender<Signal>> {
        let actions = self.core.leave(id);
        self.apply(actions);
        self.signals.remove(&id)
    }

    /// The lifecycle policy, after every change: tells the core the sessions' turns, carries out what they free, and
    /// notes what the headroom holds back from now on.
    fn settle(&mut self) {
        if let Some(realtime) = &mut self.realtime {
            let actions = self.core.set_turns(realtime.turns());
            realtime.held_back(Instant::now(), self.core.held_back());
            self.apply(actions);
        }
    }
}

/// A request's place at the admission point, from its arrival to the end of its response.
#[derive(Debug)]
pub(crate) struct Ticket {
    admission: Arc<Admission>,
    id: RequestId,
    class: SloClass,
    signal: watch::Receiver<Signal>,
    /// The request's estimated prompt tokens; 0 where the policy does not count them.
    tokens: u64,
    /// The request's session, where the admission point remembers its usage or follows its turn.
    session: Option<Key>,
    trusted: bool,
    body_bytes: u64,
    /// How long the request waited to be admitted.
    pub waited: Duration,
    /// Why the lifecycle policy deferred it.
    pub deferred: Option<Deferral>,
    /// Whether the lifecycle policy admitted it regardless, after `max_defer_s`.
    pub aged: bool,
    /// The reply cap of a realtime request the lifecycle policy degraded.
    pub reply_cap: Option<u32>,
    /// The prompt tokens the response reported.
    pub prompt_tokens: Option<u64>,
}

impl Ticket {
    /// Whether the policy may shed the request after admitting it: flow control sheds background requests.
    pub fn sheddable(&self) -> bool {
        self.class == SloClass::Background
            && matches!(self.admission.policy, Policy::FlowControl { .. })
    }

    /// Completes when the request is shed.
    pub async fn shed(&mut self) {
        // The sender goes only after it sent Shed, or as the request leaves, which drops this ticket.
        let _ = self.signal.wait_for(|signal| *signal == Signal::Shed).await;
    }

    /// Whether the policy may preempt the request before its first byte: preempt-resubmit preempts background
    /// requests.
    pub fn preemptible(&self) -> bool {
        self.class == SloClass::Background && self.admission.policy == Policy::PreemptResubmit
    }

    /// Completes when the request is preempted: it waits again, and its upstream attempt is to be dropped.
    pub async fn preempted(&mut self) {
        let _ = self.signal.wait_for(|s| *s != Signal::Admitted).await;
    }

    /// Counts the upstream attempt a preemption dropped, and waits until the request is admitted again, at most until
    /// its deadline.
    pub async fn readmitted(&mut self, deadlines: &Deadlines) -> Result<(), Answer> {
        self.admission.metrics.preempted(self.class, self.tokens);
        let class = self.class;
        let (deadline, timeout) = deadlines.queue(Instant::now());
        match tokio::time::timeout_at(deadline.into(), self.wait()).await {
            Ok(readmitted) => readmitted.map_err(|refusal| refusal.answer(class))?,
            Err(_) => return Err(deadlines.answer(Phase::Queue, timeout)),
        }
        self.admission.metrics.resubmitted(self.class);
        Ok(())
    }

    /// Records the response's first byte, which under preempt-resubmit ends a realtime request's hold on background
    /// work and makes a background request safe from preemption. False if the request was preempted first: the byte
    /// belongs to a dropped attempt and must not be relayed.
    pub fn first_byte(&mut self) -> bool {
        self.admission.policy != Policy::PreemptResubmit
            || self.admission.update(|state| {
                let actions = state.core.first_byte(self.id);
                let relayed = actions.is_some();
                state.apply(actions.unwrap_or_default());
                relayed
            })
    }

    /// Waits until the request is admitted: for at most `queue_timeout_s`, or under the lifecycle policy until it is
    /// admitted regardless after `max_defer_s`.
    async fn wait(&mut self) -> Result<(), Refusal> {
        let admission = &self.admission;
        if *self.signal.borrow() == Signal::Waiting {
            let _waiting = admission.metrics.waiting(self.class);
            let decided = self.signal.wait_for(|signal| *signal != Signal::Waiting);
            let timed_out = tokio::time::timeout(admission.max_wait, decided)
                .await
                .is_err();
            // The timer and a decision can cross: only a request that still waits is aged or refused.
            match &admission.lifecycle {
                // It refuses no request for its wait, so that background work is never starved.
                Some(lifecycle) if timed_out => {
                    if let Some(oversize) = admission.update(|state| state.core.age(self.id)) {
                        self.aged = true;
                        lifecycle.aged[usize::from(oversize)].inc();
                        return Ok(());
                    }
                }
                None if timed_out => {
                    let left = admission.update(|state| {
                        let waits = state.core.is_waiting(self.id);
                        waits.then(|| state.leave(self.id))
                    });
                    if left.is_some() {
                        admission.metrics.refused(self.class, Refusal::Timeout);
                        return Err(Refusal::Timeout);
                    }
                }
                _ => {}
            }
        }
        if *self.signal.borrow() == Signal::Closed {
            admission.metrics.refused(self.class, Refusal::Draining);
            return Err(Refusal::Draining);
        }
        Ok(())
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let now = Instant::now();
        let signal = self.admission.update(|state| {
            match (self.session.take(), self.prompt_tokens) {
                (Some(session), _) if self.class == SloClass::Realtime => {
                    if let Some(realtime) = &mut state.realtime {
                        realtime.request_ended(&session, now);
                    }
                }
                (Some(session), Some(prompt_tokens)) => {
                    let last = LastUsage {
                        trusted: self.trusted,
                        at: now,
                        usage: SessionUsage {
                            prompt_tokens,
                            body_bytes: self.body_bytes,
                        },
                    };
                    let _ = state.usages.insert(session, last);
                }
                _ => {}
            }
            state.leave(self.id)
        });
        drop(signal);
    }
}
