//! Admission: whether a request goes upstream now, waits or is refused, and which admitted requests give way to it.
//!
//! An [`Admission`] holds each request from its arrival to the end of its response, and decides at three events: an
//! arrival, a response's first byte, a departure. Its decisions are [`Action`]s, which the caller carries out: the
//! caller owns the waiting, its timeouts and the cancelling of upstream requests. The decisions depend only on the
//! order of events, so there is no clock, and a request's tokens are an estimate the caller passes in
//! ([`estimate_tokens`]).
//!
//! Under every policy, the waiting requests of a class are admitted in arrival order, and none goes ahead of a
//! waiting request of a stricter class.

use std::collections::{HashMap, VecDeque};
use std::ops::Add;
use std::time::Duration;

use flatshare_proto::SloClass;
use serde::{Deserialize, Serialize};

use crate::step::StepCost;

/// A held request, numbered in arrival order.
pub type RequestId = u64;

/// Bytes of request body per prompt token, where nothing better is known. Coding agents' requests carry 3.9 to 4.0.
pub const BYTES_PER_TOKEN: u64 = 4;

/// An admission policy with its parameters. The gateway's README says which system each one stands for in the
/// evaluation, and what it leaves out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// At most `background_max_in_flight` background requests in flight.
    StaticCap { background_max_in_flight: u32 },
    /// A background request goes upstream while the tokens of the background requests in flight, its own and
    /// `reserved_tokens` fit in `pool_tokens`. A request that cannot fit beside the reservation goes alone, so it
    /// cannot hold up the queue for good.
    TokenReservation {
        pool_tokens: u64,
        reserved_tokens: u64,
    },
    /// A request goes upstream while the requests in flight, of every class, are fewer than its class's ceiling. A
    /// blocked realtime or interactive request sheds the newest background requests in flight, if that is enough to
    /// let it in.
    FlowControl { ceilings: Ceilings },
    /// A realtime arrival preempts the background requests in flight that have no first byte yet: they wait at the
    /// front of the queue, and background requests wait while any realtime request has none.
    PreemptResubmit,
    /// Realtime requests go upstream at once and are never refused, and background requests yield to the realtime
    /// sessions' turns ([`Lifecycle`]). Interactive requests are not held.
    Lifecycle(Lifecycle),
}

impl Policy {
    /// Whether the policy decides for requests of `class`. Requests of the other classes need not arrive: they go
    /// upstream at once and count towards nothing.
    pub const fn holds(&self, class: SloClass) -> bool {
        match self {
            Self::StaticCap { .. } | Self::TokenReservation { .. } => {
                matches!(class, SloClass::Background)
            }
            Self::FlowControl { .. } => true,
            Self::PreemptResubmit | Self::Lifecycle(_) => !matches!(class, SloClass::Interactive),
        }
    }
}

/// Flow control's holdback ceilings, by class. They do not increase from realtime to background, so as the engine
/// fills up, the lower classes are held back first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ceilings {
    pub realtime: u32,
    pub interactive: u32,
    pub background: u32,
}

impl Ceilings {
    const fn of(&self, class: SloClass) -> u32 {
        match class {
            SloClass::Realtime => self.realtime,
            SloClass::Interactive => self.interactive,
            SloClass::Background => self.background,
        }
    }
}

/// The lifecycle policy's three mechanisms, each of which may be off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lifecycle {
    /// The KV pool, in tokens.
    pub pool_tokens: u64,
    /// The KV of one realtime turn, its prompt and its reply, in tokens.
    pub headroom_tokens: u64,
    /// KV headroom: while realtime sessions are armed, a background request goes upstream only if the background
    /// requests in flight and its own leave `headroom_tokens` of the pool free for each armed session.
    pub headroom: Option<Trigger>,
    /// A bound on the prefill work background requests bring into a critical window.
    pub throttle: Option<Throttle>,
    /// Degraded replies: a realtime request that arrives while the background requests in flight leave less than
    /// `headroom_tokens` of the pool free has its reply capped at this many tokens.
    pub degrade_max_tokens: Option<u32>,
}

/// Which realtime sessions arm the headroom.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Trigger {
    /// From the user's speech onset to the reply's first audio.
    Onset,
    /// The critical window alone.
    Request,
}

impl Trigger {
    /// How many of the sessions `turns` counts are armed.
    pub const fn armed(self, turns: Turns) -> u32 {
        match self {
            Self::Onset => turns.speaking + turns.critical,
            Self::Request => turns.critical,
        }
    }
}

/// While any realtime session is in its critical window, the background requests admitted in the window may take
/// `budget` of predicted prefill time in all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Throttle {
    pub budget: Duration,
    /// The engine's step budget, `--max-num-batched-tokens`: a lone prefill runs in steps of this many tokens.
    pub step_tokens: u64,
}

impl Throttle {
    /// The predicted time of a lone prefill, by the RTX 5060 Ti's step model: another engine or GPU needs its own fit.
    fn prefill(&self, estimate: Estimate) -> Duration {
        // vLLM computes at least the last prompt token.
        let new = estimate.new.max(1);
        let cached = estimate.tokens.saturating_sub(new);
        let ms = StepCost::rtx_5060_ti().prefill_ms(new, cached, self.step_tokens);
        Duration::from_secs_f64(ms.max(0.0) / 1e3)
    }
}

/// How many realtime sessions are in the phases of a turn that the lifecycle policy acts on. The caller tracks each
/// session from its lifecycle events and its realtime requests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Turns {
    /// The user is speaking.
    pub speaking: u32,
    /// The critical window: from the end of the user's turn, or the realtime request if it comes first, to the
    /// reply's first audio.
    pub critical: u32,
}

/// Why the lifecycle policy holds a background request back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Deferral {
    /// The headroom of the armed realtime sessions.
    Headroom,
    /// The critical window's prefill budget.
    Critical,
}

impl Deferral {
    pub const ALL: [Self; 2] = [Self::Headroom, Self::Critical];

    /// The name, also a metric label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Headroom => "headroom",
            Self::Critical => "critical",
        }
    }
}

/// A decision about a held request, for the caller to carry out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// The waiting request goes upstream.
    Admit(RequestId),
    /// The admitted request is preempted: its upstream request is cancelled, and it waits to go again.
    Preempt(RequestId),
    /// The admitted request is shed: its upstream request is cancelled and it fails. It is no longer held.
    Shed(RequestId),
}

/// A request that arrived and is now held.
#[derive(Debug, PartialEq, Eq)]
pub struct Arrival {
    pub id: RequestId,
    /// Admitted at once; otherwise it waits for an [`Action::Admit`].
    pub admitted: bool,
    /// What the arrival did to other held requests.
    pub actions: Vec<Action>,
    /// Why the lifecycle policy holds a waiting request back: what holds the first waiting request of its class.
    pub deferred: Option<Deferral>,
    /// The reply cap of a realtime request the lifecycle policy degraded.
    pub reply_cap: Option<u32>,
}

/// A request that would have to wait was refused, because a bound of the queues was reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueFull {
    /// `queue_limit`, on its class's queue.
    Class,
    /// `max_waiting`, on every class's together.
    Total,
}

/// What an admission point holds on the engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Held {
    /// Admitted requests by class, strictest first.
    pub admitted: [u32; 3],
    /// The estimated tokens of the admitted background requests.
    pub background_tokens: u64,
    /// Admitted realtime requests without a first byte, under [`Policy::PreemptResubmit`].
    pub realtime_pending: u32,
    /// The realtime sessions' turns, under [`Policy::Lifecycle`].
    #[serde(flatten)]
    pub turns: Turns,
}

impl Held {
    const fn background(&self) -> u32 {
        self.admitted[SloClass::Background as usize]
    }

    fn in_flight(&self) -> u32 {
        self.admitted.iter().sum()
    }
}

impl Add for Held {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            admitted: std::array::from_fn(|i| self.admitted[i] + other.admitted[i]),
            background_tokens: self.background_tokens + other.background_tokens,
            realtime_pending: self.realtime_pending + other.realtime_pending,
            turns: Turns {
                speaking: self.turns.speaking + other.turns.speaking,
                critical: self.turns.critical + other.turns.critical,
            },
        }
    }
}

/// The requests at the admission point and the policy that decides for them.
#[derive(Debug)]
pub struct Admission {
    policy: Policy,
    /// The waiting requests of one class, and of all of them together, at most.
    queue_limit: usize,
    max_waiting: usize,
    next_id: RequestId,
    requests: HashMap<RequestId, Request>,
    /// Waiting requests by class, in arrival order; a preempted request goes back to the front.
    waiting: [VecDeque<RequestId>; 3],
    /// The admitted background requests, oldest first.
    background: Vec<RequestId>,
    /// What this point holds on the engine, and what another one does ([`Admission::set_elsewhere`]).
    own: Held,
    elsewhere: Held,
    /// The predicted prefill time of the background requests admitted in the current critical window.
    window_prefill: Duration,
}

/// A held request.
#[derive(Debug)]
struct Request {
    class: SloClass,
    tokens: u64,
    /// A background request's predicted prefill time under the lifecycle policy's throttle; zero otherwise.
    prefill: Duration,
    admitted: bool,
    first_byte: bool,
}

impl Admission {
    /// An admission point holding nothing.
    pub fn new(policy: Policy, queue_limit: usize, max_waiting: usize) -> Self {
        Self {
            policy,
            queue_limit,
            max_waiting,
            next_id: 0,
            requests: HashMap::new(),
            waiting: Default::default(),
            background: Vec::new(),
            own: Held::default(),
            elsewhere: Held::default(),
            window_prefill: Duration::ZERO,
        }
    }

    /// A request of `class` with an estimated prompt arrives. It is admitted at once if it fits and no request of its
    /// class or a stricter one waits; otherwise it waits, unless a queue is full.
    pub fn arrive(&mut self, class: SloClass, estimate: Estimate) -> Result<Arrival, QueueFull> {
        let prefill = match self.policy {
            Policy::Lifecycle(Lifecycle {
                throttle: Some(throttle),
                ..
            }) if class == SloClass::Background => throttle.prefill(estimate),
            _ => Duration::ZERO,
        };
        let request = Request {
            class,
            tokens: estimate.tokens,
            prefill,
            admitted: false,
            first_byte: false,
        };
        let mut actions = Vec::new();
        let behind = self.waiting[..=index(class)].iter().any(|q| !q.is_empty());
        let admitted = !behind && (self.fits(&request) || self.make_room(class, &mut actions));
        let mut deferred = None;
        if !admitted {
            let queue = &self.waiting[index(class)];
            if queue.len() >= self.queue_limit {
                return Err(QueueFull::Class);
            }
            if self.waiting.iter().map(VecDeque::len).sum::<usize>() >= self.max_waiting {
                return Err(QueueFull::Total);
            }
            let first = queue.front().map_or(&request, |id| &self.requests[id]);
            deferred = self.blocking(first);
        }
        let reply_cap = self.reply_cap(class);
        let id = self.next_id;
        self.next_id += 1;
        self.requests.insert(id, request);
        if admitted {
            self.admit(id);
            if class == SloClass::Realtime && self.policy == Policy::PreemptResubmit {
                self.preempt(&mut actions);
            }
        } else {
            self.waiting[index(class)].push_back(id);
        }
        Ok(Arrival {
            id,
            admitted,
            actions,
            deferred,
            reply_cap,
        })
    }

    /// The admitted request's response produced its first byte. `None` if the request is not admitted (it was
    /// preempted first): the byte belongs to a cancelled upstream request and must not be relayed.
    pub fn first_byte(&mut self, id: RequestId) -> Option<Vec<Action>> {
        let request = self.requests.get_mut(&id).filter(|r| r.admitted)?;
        let mut actions = Vec::new();
        let first = !std::mem::replace(&mut request.first_byte, true);
        if first && request.class == SloClass::Realtime && self.policy == Policy::PreemptResubmit {
            self.own.realtime_pending -= 1;
            self.dispatch(&mut actions);
        }
        Some(actions)
    }

    /// The request leaves, waiting or admitted: its response ended, or it gave up. What it held is freed, which may
    /// admit others. Leaving again, or after being shed, does nothing.
    pub fn leave(&mut self, id: RequestId) -> Vec<Action> {
        let mut actions = Vec::new();
        if let Some(request) = self.requests.remove(&id) {
            if request.admitted {
                self.release(id, &request);
            } else {
                self.waiting[index(request.class)].retain(|&waiting| waiting != id);
            }
            self.dispatch(&mut actions);
        }
        actions
    }

    /// The waiting request has waited as long as the caller lets a request be deferred: it is admitted regardless, so
    /// that background work is never starved. Returns whether it was `oversize`, its estimate alone over what the
    /// headroom of the sessions armed now leaves the background requests; `None` if it is not waiting.
    pub fn age(&mut self, id: RequestId) -> Option<bool> {
        let request = self.requests.get(&id).filter(|r| !r.admitted)?;
        let oversize = self
            .background_limit()
            .is_some_and(|limit| request.tokens > limit);
        self.waiting[index(request.class)].retain(|&waiting| waiting != id);
        self.admit(id);
        Some(oversize)
    }

    /// Admits nothing more: every waiting request leaves, and their ids are returned for the caller to refuse. The
    /// admitted requests stay until they leave.
    pub fn close(&mut self) -> Vec<RequestId> {
        let waiting: Vec<RequestId> = self.waiting.iter_mut().flat_map(std::mem::take).collect();
        for id in &waiting {
            self.requests.remove(id);
        }
        waiting
    }

    /// The realtime sessions' turns changed (only the lifecycle policy reads them): what that frees goes upstream.
    pub fn set_turns(&mut self, turns: Turns) -> Vec<Action> {
        self.recount(Held { turns, ..self.own }, self.elsewhere)
    }

    /// What another admission point holds on the same engine changed: what that frees goes upstream. The policies count
    /// it with this point's own, and cannot shed or preempt it. As a gateway reloads, its predecessor admits nothing
    /// more, and what it still holds only shrinks.
    pub fn set_elsewhere(&mut self, elsewhere: Held) -> Vec<Action> {
        self.recount(self.own, elsewhere)
    }

    /// What this point holds on the engine, with what it counts of another's.
    pub fn held(&self) -> Held {
        self.own + self.elsewhere
    }

    /// The estimated tokens of the background requests the lifecycle policy's headroom holds back now: every waiting
    /// one, while the first of them waits for the headroom.
    pub fn held_back(&self) -> u64 {
        let waiting = &self.waiting[index(SloClass::Background)];
        let first = waiting.front().map(|id| &self.requests[id]);
        if first.and_then(|request| self.blocking(request)) != Some(Deferral::Headroom) {
            return 0;
        }
        waiting.iter().map(|id| self.requests[id].tokens).sum()
    }

    /// Whether the request is held and waiting.
    pub fn is_waiting(&self, id: RequestId) -> bool {
        self.requests.get(&id).is_some_and(|r| !r.admitted)
    }

    /// Whether a request may go upstream beside the admitted ones.
    fn fits(&self, request: &Request) -> bool {
        let held = self.held();
        match self.policy {
            Policy::FlowControl { ceilings } => held.in_flight() < ceilings.of(request.class),
            _ if request.class != SloClass::Background => true,
            Policy::StaticCap {
                background_max_in_flight,
            } => held.background() < background_max_in_flight,
            Policy::TokenReservation {
                pool_tokens,
                reserved_tokens,
            } => {
                held.background() == 0
                    || held.background_tokens + request.tokens + reserved_tokens <= pool_tokens
            }
            Policy::PreemptResubmit => held.realtime_pending == 0,
            Policy::Lifecycle(_) => self.blocking(request).is_none(),
        }
    }

    /// What holds a background request back under the lifecycle policy, if anything: the headroom first, then the
    /// critical window's prefill budget.
    fn blocking(&self, request: &Request) -> Option<Deferral> {
        let Policy::Lifecycle(lifecycle) = self.policy else {
            return None;
        };
        let held = self.held();
        if self
            .background_limit()
            .is_some_and(|limit| held.background_tokens + request.tokens > limit)
        {
            return Some(Deferral::Headroom);
        }
        let spent = self.window_prefill + request.prefill;
        lifecycle
            .throttle
            .is_some_and(|throttle| held.turns.critical > 0 && spent > throttle.budget)
            .then_some(Deferral::Critical)
    }

    /// The tokens the background requests in flight may hold while the headroom keeps room for the armed sessions;
    /// `None` while none is armed, or without the headroom.
    fn background_limit(&self) -> Option<u64> {
        let Policy::Lifecycle(lifecycle) = self.policy else {
            return None;
        };
        let armed = lifecycle.headroom?.armed(self.held().turns);
        let headroom = lifecycle.headroom_tokens.saturating_mul(armed.into());
        (armed > 0).then(|| lifecycle.pool_tokens.saturating_sub(headroom))
    }

    /// The reply cap of a request of `class` that arrives now: the lifecycle policy degrades a realtime one when the
    /// background requests in flight leave less than one turn's headroom free.
    fn reply_cap(&self, class: SloClass) -> Option<u32> {
        let used = self.held().background_tokens;
        match self.policy {
            Policy::Lifecycle(lifecycle)
                if class == SloClass::Realtime
                    && used + lifecycle.headroom_tokens > lifecycle.pool_tokens =>
            {
                lifecycle.degrade_max_tokens
            }
            _ => None,
        }
    }

    /// Flow control's eviction: sheds the newest background requests in flight that keep a realtime or interactive
    /// request above its ceiling. Sheds nothing unless shedding is enough.
    fn make_room(&mut self, class: SloClass, actions: &mut Vec<Action>) -> bool {
        let Policy::FlowControl { ceilings } = self.policy else {
            return false;
        };
        let excess = (self.held().in_flight() + 1).saturating_sub(ceilings.of(class)) as usize;
        if class == SloClass::Background || excess > self.background.len() {
            return false;
        }
        let kept = self.background.len() - excess;
        for id in self.background.split_off(kept).into_iter().rev() {
            let request = self
                .requests
                .remove(&id)
                .expect("admitted requests are held");
            self.release(id, &request);
            actions.push(Action::Shed(id));
        }
        true
    }

    /// Preempt-resubmit, as a realtime request is admitted: the admitted background requests without a first byte go
    /// back to the front of the queue, oldest first.
    fn preempt(&mut self, actions: &mut Vec<Action>) {
        let requests = &self.requests;
        let preempted: Vec<RequestId> = self
            .background
            .extract_if(.., |id| !requests[id].first_byte)
            .collect();
        for &id in preempted.iter().rev() {
            let mut request = self
                .requests
                .remove(&id)
                .expect("admitted requests are held");
            self.release(id, &request);
            request.admitted = false;
            self.requests.insert(id, request);
            self.waiting[index(SloClass::Background)].push_front(id);
        }
        actions.extend(preempted.into_iter().map(Action::Preempt));
    }

    /// Counts what is held anew, and admits what the change lets in. A critical window opens, with its whole prefill
    /// budget, as the sessions in one go from none to some.
    fn recount(&mut self, own: Held, elsewhere: Held) -> Vec<Action> {
        if self.held().turns.critical == 0 && (own + elsewhere).turns.critical > 0 {
            self.window_prefill = Duration::ZERO;
        }
        (self.own, self.elsewhere) = (own, elsewhere);
        let mut actions = Vec::new();
        self.dispatch(&mut actions);
        actions
    }

    /// Admits waiting requests, the strictest class first and each class in arrival order, until one does not fit:
    /// nothing goes ahead of a waiting request of a stricter class.
    fn dispatch(&mut self, actions: &mut Vec<Action>) {
        for class in SloClass::ALL {
            while let Some(&id) = self.waiting[index(class)].front() {
                if !self.fits(&self.requests[&id]) && !self.make_room(class, actions) {
                    return;
                }
                self.waiting[index(class)].pop_front();
                self.admit(id);
                actions.push(Action::Admit(id));
            }
        }
    }

    /// Counts what an admitted request holds.
    fn admit(&mut self, id: RequestId) {
        let in_window = self.held().turns.critical > 0;
        let request = self
            .requests
            .get_mut(&id)
            .expect("only held requests are admitted");
        request.admitted = true;
        self.own.admitted[index(request.class)] += 1;
        match request.class {
            SloClass::Background => {
                self.background.push(id);
                self.own.background_tokens += request.tokens;
                if in_window {
                    self.window_prefill += request.prefill;
                }
            }
            SloClass::Realtime if self.policy == Policy::PreemptResubmit => {
                self.own.realtime_pending += 1;
            }
            _ => {}
        }
    }

    /// Frees what an admitted request held.
    fn release(&mut self, id: RequestId, request: &Request) {
        self.own.admitted[index(request.class)] -= 1;
        match request.class {
            SloClass::Background => {
                self.background.retain(|&admitted| admitted != id);
                self.own.background_tokens -= request.tokens;
            }
            SloClass::Realtime if self.policy == Policy::PreemptResubmit && !request.first_byte => {
                self.own.realtime_pending -= 1;
            }
            _ => {}
        }
    }
}

/// The index of a class in per-class arrays, strictest first.
const fn index(class: SloClass) -> usize {
    class as usize
}

/// What the engine reported for the last request of a session: its prompt tokens, and the size of its body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionUsage {
    pub prompt_tokens: u64,
    pub body_bytes: u64,
}

/// A request's prompt, as [`estimate_tokens`] estimates it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Estimate {
    /// The prompt tokens.
    pub tokens: u64,
    /// Those beyond the session's last reported prompt: all of them when no report anchors the estimate.
    pub new: u64,
}

/// A request's prompt tokens, estimated without a tokenizer. An agent's next turn resends the conversation with more
/// added, so a body at least as large as its session's last is that request's prompt tokens plus the growth, at
/// [`BYTES_PER_TOKEN`]. A smaller body is another conversation (a subagent shares its parent's session) or a compacted
/// one, and it is estimated, like a session without a usage, as the whole body at that rate. At least one token.
pub fn estimate_tokens(body_bytes: u64, last: Option<SessionUsage>) -> Estimate {
    match last {
        Some(last) if body_bytes >= last.body_bytes => {
            let new = (body_bytes - last.body_bytes) / BYTES_PER_TOKEN;
            Estimate {
                tokens: last.prompt_tokens.saturating_add(new).max(1),
                new,
            }
        }
        _ => {
            let tokens = (body_bytes / BYTES_PER_TOKEN).max(1);
            Estimate {
                tokens,
                new: tokens,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use SloClass::*;

    /// A point with queues of 8 and no bound on all of them together.
    fn point(policy: Policy) -> Admission {
        Admission::new(policy, 8, usize::MAX)
    }

    fn static_cap(background_max_in_flight: u32) -> Policy {
        Policy::StaticCap {
            background_max_in_flight,
        }
    }

    fn flow_control(realtime: u32, interactive: u32, background: u32) -> Policy {
        Policy::FlowControl {
            ceilings: Ceilings {
                realtime,
                interactive,
                background,
            },
        }
    }

    /// A prompt of `tokens` tokens, all new.
    fn estimate(tokens: u64) -> Estimate {
        Estimate {
            tokens,
            new: tokens,
        }
    }

    fn admitted(admission: &mut Admission, class: SloClass, tokens: u64) -> RequestId {
        let arrival = admission.arrive(class, estimate(tokens)).unwrap();
        assert!(arrival.admitted, "{class} {tokens} waits");
        assert_eq!(arrival.actions, []);
        arrival.id
    }

    fn waits(admission: &mut Admission, class: SloClass, tokens: u64) -> RequestId {
        let arrival = admission.arrive(class, estimate(tokens)).unwrap();
        assert!(!arrival.admitted, "{class} {tokens} is admitted");
        assert_eq!(arrival.actions, []);
        arrival.id
    }

    #[test]
    fn a_static_cap_holds_background_requests_and_queues_the_rest_in_order() {
        let policy = static_cap(2);
        assert!(policy.holds(Background) && !policy.holds(Realtime) && !policy.holds(Interactive));
        let mut a = Admission::new(policy, 2, usize::MAX);
        let first = admitted(&mut a, Background, 0);
        let second = admitted(&mut a, Background, 0);
        let third = waits(&mut a, Background, 0);
        let fourth = waits(&mut a, Background, 0);
        assert_eq!(a.arrive(Background, estimate(0)), Err(QueueFull::Class));

        assert_eq!(a.leave(second), [Action::Admit(third)]);
        // A waiting request that leaves frees its place in the queue, and admits nothing.
        assert_eq!(a.leave(fourth), []);
        assert!(!a.is_waiting(fourth));
        let fifth = waits(&mut a, Background, 0);
        assert_eq!(a.leave(first), [Action::Admit(fifth)]);
        assert_eq!(a.leave(first), [], "leaving twice does nothing");
        assert_eq!(a.held().admitted, [0, 0, 2]);
    }

    #[test]
    fn the_queues_hold_at_most_max_waiting_in_all() {
        let mut a = Admission::new(flow_control(1, 1, 1), 8, 2);
        admitted(&mut a, Interactive, 0);
        waits(&mut a, Interactive, 0);
        waits(&mut a, Background, 0);
        // Each class's queue has room, and all of them together have none.
        for class in SloClass::ALL {
            assert_eq!(a.arrive(class, estimate(0)), Err(QueueFull::Total));
        }
        // A class the policy does not hold never waits, so the bound never refuses it.
        let mut a = Admission::new(static_cap(1), 8, 0);
        admitted(&mut a, Background, 0);
        assert_eq!(a.arrive(Background, estimate(0)), Err(QueueFull::Total));
        admitted(&mut a, Realtime, 0);
    }

    #[test]
    fn token_reservation_admits_background_while_its_tokens_fit_beside_the_reservation() {
        let mut a = point(Policy::TokenReservation {
            pool_tokens: 1_000,
            reserved_tokens: 200,
        });
        let small = admitted(&mut a, Background, 300);
        let medium = admitted(&mut a, Background, 500);
        // 300 + 500 + 300 + 200 > 1,000. The 50 behind it waits too: the queue is first in, first out.
        let large = waits(&mut a, Background, 300);
        let tiny = waits(&mut a, Background, 50);
        admitted(&mut a, Realtime, 5_000);
        assert_eq!(a.leave(small), [Action::Admit(large)]);
        // A head that leaves lets the request behind it in.
        let head = waits(&mut a, Background, 900);
        assert_eq!(a.leave(medium), [Action::Admit(tiny)]);
        let behind = waits(&mut a, Background, 100);
        assert_eq!(a.leave(head), [Action::Admit(behind)]);
        for id in [large, tiny, behind] {
            assert_eq!(a.leave(id), []);
        }

        // A request too large to fit beside the reservation goes alone, and then holds everything back.
        let huge = admitted(&mut a, Background, 900);
        let next = waits(&mut a, Background, 1);
        assert_eq!(a.leave(huge), [Action::Admit(next)]);
    }

    #[test]
    fn flow_control_dispatches_bands_strictly_and_each_in_arrival_order() {
        let mut a = point(flow_control(2, 2, 1));
        let interactive = admitted(&mut a, Interactive, 0);
        let early_background = waits(&mut a, Background, 0);
        let second_interactive = admitted(&mut a, Interactive, 0);
        // Two in flight and no background request among them to shed: realtime waits too.
        let realtime = waits(&mut a, Realtime, 0);
        let late_background = waits(&mut a, Background, 0);
        let late_interactive = waits(&mut a, Interactive, 0);

        assert_eq!(a.leave(interactive), [Action::Admit(realtime)]);
        assert_eq!(
            a.leave(second_interactive),
            [Action::Admit(late_interactive)]
        );
        assert_eq!(a.leave(realtime), []);
        assert_eq!(a.leave(late_interactive), [Action::Admit(early_background)]);
        assert_eq!(a.leave(early_background), [Action::Admit(late_background)]);
    }

    #[test]
    fn flow_control_sheds_the_newest_background_requests_for_a_blocked_stricter_one() {
        let mut a = point(flow_control(2, 2, 2));
        let older = admitted(&mut a, Background, 7);
        let newer = admitted(&mut a, Background, 5);
        let realtime = a.arrive(Realtime, estimate(0)).unwrap();
        assert!(realtime.admitted);
        assert_eq!(realtime.actions, [Action::Shed(newer)]);
        assert_eq!(a.held().background_tokens, 7);
        assert_eq!(a.leave(newer), [], "a shed request is no longer held");
        let second = a.arrive(Realtime, estimate(0)).unwrap();
        assert_eq!(second.actions, [Action::Shed(older)]);
        // Nothing left to shed.
        let third = waits(&mut a, Realtime, 0);
        let background = waits(&mut a, Background, 0);
        assert_eq!(a.leave(realtime.id), [Action::Admit(third)]);
        assert_eq!(a.leave(second.id), [Action::Admit(background)]);
    }

    #[test]
    fn flow_control_sheds_only_when_shedding_is_enough() {
        let mut a = point(flow_control(4, 2, 2));
        let older = admitted(&mut a, Background, 0);
        let newer = admitted(&mut a, Background, 0);
        let realtime = admitted(&mut a, Realtime, 0);
        admitted(&mut a, Realtime, 0);
        // Four in flight against a ceiling of two: three would have to go, and only two can be shed.
        let interactive = waits(&mut a, Interactive, 0);
        assert_eq!(
            a.leave(realtime),
            [
                Action::Shed(newer),
                Action::Shed(older),
                Action::Admit(interactive)
            ]
        );
    }

    #[test]
    fn a_realtime_arrival_preempts_background_requests_without_a_first_byte() {
        let policy = Policy::PreemptResubmit;
        assert!(policy.holds(Realtime) && policy.holds(Background) && !policy.holds(Interactive));
        let mut a = point(policy);
        let streaming = admitted(&mut a, Background, 1);
        let prefilling = admitted(&mut a, Background, 2);
        assert_eq!(a.first_byte(streaming), Some(vec![]));
        let realtime = a.arrive(Realtime, estimate(0)).unwrap();
        assert!(realtime.admitted);
        assert_eq!(realtime.actions, [Action::Preempt(prefilling)]);
        assert!(a.is_waiting(prefilling));
        assert_eq!(a.held().background_tokens, 1);
        assert_eq!(
            a.first_byte(prefilling),
            None,
            "a byte from a preempted request is not relayed"
        );
        // Background that arrives while the realtime request waits for its first byte waits behind it.
        let arriving = waits(&mut a, Background, 0);
        assert_eq!(
            a.first_byte(realtime.id),
            Some(vec![Action::Admit(prefilling), Action::Admit(arriving)])
        );
        assert_eq!(a.held().admitted, [1, 0, 3]);
        // Once the realtime request has its first byte, it preempts nothing more.
        assert_eq!(a.first_byte(realtime.id), Some(vec![]));
        assert_eq!(a.leave(realtime.id), []);
        // A preempted request whose client leaves is not admitted again.
        let second = a.arrive(Realtime, estimate(0)).unwrap();
        assert_eq!(second.actions.len(), 2);
        assert_eq!(a.leave(prefilling), []);
        assert_eq!(a.first_byte(second.id), Some(vec![Action::Admit(arriving)]));
    }

    #[test]
    fn background_waits_until_every_realtime_request_has_a_first_byte_or_has_left() {
        let mut a = point(Policy::PreemptResubmit);
        let preempted = admitted(&mut a, Background, 0);
        let first = a.arrive(Realtime, estimate(0)).unwrap();
        assert_eq!(first.actions, [Action::Preempt(preempted)]);
        let second = admitted(&mut a, Realtime, 0);
        let background = waits(&mut a, Background, 0);
        // A preempted request that leaves is not admitted again.
        assert_eq!(a.leave(preempted), []);
        assert_eq!(a.first_byte(first.id), Some(vec![]));
        // A realtime request whose response failed before its first byte ends its wait too.
        assert_eq!(a.leave(second), [Action::Admit(background)]);
    }

    #[test]
    fn tokens_are_estimated_from_the_last_usage_of_the_session() {
        assert_eq!(estimate_tokens(4_000, None), estimate(1_000));
        assert_eq!(estimate_tokens(3, None), estimate(1));
        let last = SessionUsage {
            prompt_tokens: 18_342,
            body_bytes: 64_000,
        };
        let grown = |tokens, new| Estimate { tokens, new };
        assert_eq!(estimate_tokens(64_000, Some(last)), grown(18_342, 0));
        assert_eq!(estimate_tokens(66_000, Some(last)), grown(18_842, 500));
        // A smaller body is another conversation, such as a subagent's in its parent's session.
        assert_eq!(estimate_tokens(4_000, Some(last)), estimate(1_000));
    }

    const POOL: u64 = 10_000;
    const TURN: u64 = 1_000;
    const THROTTLE: Throttle = Throttle {
        budget: Duration::from_millis(300),
        step_tokens: 512,
    };

    /// The lifecycle policy with every mechanism on, armed from speech onset, and replies capped at 16 tokens.
    const FULL: Lifecycle = Lifecycle {
        pool_tokens: POOL,
        headroom_tokens: TURN,
        headroom: Some(Trigger::Onset),
        throttle: Some(THROTTLE),
        degrade_max_tokens: Some(16),
    };

    fn turns(speaking: u32, critical: u32) -> Turns {
        Turns { speaking, critical }
    }

    /// 512 new tokens after `context` cached ones: 38 ms of prefill on an empty context, 269 ms after 30,000.
    fn chunk(context: u64) -> Estimate {
        Estimate {
            tokens: context + 512,
            new: 512,
        }
    }

    #[test]
    fn a_prefill_is_priced_by_the_engine_it_runs_on() {
        let ms = |estimate| THROTTLE.prefill(estimate).as_secs_f64() * 1e3;
        assert!((ms(chunk(0)) - 38.2).abs() < 0.1);
        assert!((ms(chunk(30_000)) - 268.7).abs() < 0.1);
        // A cached prompt still costs the step that computes its last token.
        let resent = Estimate {
            tokens: 30_000,
            new: 0,
        };
        let last_token = StepCost::rtx_5060_ti().prefill_ms(1, 29_999, 512);
        assert!((ms(resent) - last_token).abs() < 1e-6);
        // Another engine's step budget: 1,024 tokens in one step, not two.
        let wide = Throttle {
            step_tokens: 1_024,
            ..THROTTLE
        };
        assert!(wide.prefill(estimate(1_024)) < THROTTLE.prefill(estimate(1_024)));
    }

    #[test]
    fn realtime_goes_upstream_at_once_whatever_waits() {
        let policy = Policy::Lifecycle(FULL);
        assert!(policy.holds(Realtime) && policy.holds(Background) && !policy.holds(Interactive));
        let mut a = Admission::new(policy, 1, usize::MAX);
        assert_eq!(a.set_turns(turns(0, 1)), []);
        let deferred = waits(&mut a, Background, 9_500);
        assert_eq!(a.arrive(Background, estimate(1)), Err(QueueFull::Class));
        // The background queue is full and its head waits: a realtime request still goes, and takes nothing from the
        // background requests.
        let realtime = a.arrive(Realtime, estimate(0)).unwrap();
        assert!(realtime.admitted);
        assert_eq!((realtime.actions, realtime.deferred), (vec![], None));
        assert_eq!(a.leave(realtime.id), []);
        assert!(a.is_waiting(deferred));
    }

    #[test]
    fn the_headroom_defers_background_while_a_turn_is_imminent() {
        let mut a = point(Policy::Lifecycle(Lifecycle {
            throttle: None,
            degrade_max_tokens: None,
            ..FULL
        }));
        // With no session armed, background holds what it will.
        let early = admitted(&mut a, Background, 8_500);
        assert_eq!(a.set_turns(turns(1, 0)), []);
        // 8,500 + 400 leaves one turn's 1,000 free; 200 more would not.
        let small = admitted(&mut a, Background, 400);
        let arrival = a.arrive(Background, estimate(200)).unwrap();
        assert!(!arrival.admitted);
        assert_eq!(arrival.deferred, Some(Deferral::Headroom));
        assert_eq!((a.held().background_tokens, a.held_back()), (8_900, 200));
        // Each armed session has its own headroom.
        assert_eq!(a.set_turns(turns(1, 1)), []);
        assert_eq!(a.leave(small), []);
        // The early request ends, and the deferred one fits beside the headroom of both.
        assert_eq!(a.leave(early), [Action::Admit(arrival.id)]);
        assert_eq!((a.held().background_tokens, a.held_back()), (200, 0));
        assert_eq!(a.set_turns(Turns::default()), []);
        admitted(&mut a, Background, 9_800);
    }

    #[test]
    fn the_request_trigger_arms_only_the_critical_window() {
        let mut a = point(Policy::Lifecycle(Lifecycle {
            headroom: Some(Trigger::Request),
            throttle: None,
            ..FULL
        }));
        assert_eq!(a.set_turns(turns(2, 0)), []);
        admitted(&mut a, Background, 9_000);
        assert_eq!(a.set_turns(turns(1, 1)), []);
        let deferred = waits(&mut a, Background, 1);
        // The reply's first audio ends the window; the other user still speaking arms nothing.
        assert_eq!(a.set_turns(turns(1, 0)), [Action::Admit(deferred)]);
    }

    #[test]
    fn the_critical_window_spends_a_budget_of_predicted_prefill_time() {
        let mut a = point(Policy::Lifecycle(Lifecycle {
            headroom: None,
            degrade_max_tokens: None,
            ..FULL
        }));
        // Admitted before the window, so not charged to it.
        a.arrive(Background, chunk(30_000)).unwrap();
        assert_eq!(a.set_turns(turns(0, 1)), []);
        // 512 tokens after 30,000 take 269 ms of the 300 ms budget, and 512 after none 38 ms more.
        assert!(a.arrive(Background, chunk(30_000)).unwrap().admitted);
        let shallow = a.arrive(Background, chunk(0)).unwrap();
        assert_eq!(
            (shallow.admitted, shallow.deferred),
            (false, Some(Deferral::Critical))
        );
        assert_eq!(a.held_back(), 0, "the headroom does not hold it back");
        // Another session's window overlaps this one: still one window.
        assert_eq!(a.set_turns(turns(0, 2)), []);
        assert_eq!(a.set_turns(turns(0, 0)), [Action::Admit(shallow.id)]);

        // A new window has the whole budget again: seven shallow chunks fit, an eighth does not.
        assert_eq!(a.set_turns(turns(0, 1)), []);
        for _ in 0..7 {
            assert!(a.arrive(Background, chunk(0)).unwrap().admitted);
        }
        assert!(!a.arrive(Background, chunk(0)).unwrap().admitted);
    }

    #[test]
    fn aging_admits_a_deferred_request_regardless() {
        let mut a = point(Policy::Lifecycle(FULL));
        // Four armed sessions leave background 6,000 tokens: 7,000 cannot go even alone.
        assert_eq!(a.set_turns(turns(4, 0)), []);
        let oversize = waits(&mut a, Background, 7_000);
        let behind = a.arrive(Background, estimate(100)).unwrap();
        assert_eq!(behind.deferred, Some(Deferral::Headroom));
        assert_eq!(a.held_back(), 7_100);
        assert_eq!(a.age(oversize), Some(true));
        assert_eq!(a.age(oversize), None, "it is no longer waiting");
        // 100 tokens would fit alone; behind the aged request they do not.
        assert!(a.is_waiting(behind.id));
        assert_eq!(a.age(behind.id), Some(false));
        assert_eq!((a.held().admitted, a.held_back()), ([0, 0, 2], 0));

        // An aged prefill spends the critical window's budget: a cold 4,000-token one takes more than all of it.
        let mut a = point(Policy::Lifecycle(FULL));
        assert_eq!(a.set_turns(turns(0, 1)), []);
        let cold = a.arrive(Background, estimate(4_000)).unwrap();
        assert_eq!(cold.deferred, Some(Deferral::Critical));
        let behind = waits(&mut a, Background, 100);
        assert_eq!(a.age(cold.id), Some(false));
        assert!(a.is_waiting(behind));
        assert_eq!(a.set_turns(turns(0, 0)), [Action::Admit(behind)]);
    }

    #[test]
    fn degrade_caps_a_realtime_reply_when_the_headroom_was_not_kept() {
        // Degrade alone: nothing keeps background from filling the pool while a turn is imminent.
        let alone = Lifecycle {
            headroom: None,
            throttle: None,
            ..FULL
        };
        let cap = |lifecycle: Lifecycle, background: u64| {
            let mut a = point(Policy::Lifecycle(lifecycle));
            assert_eq!(a.set_turns(turns(1, 0)), []);
            admitted(&mut a, Background, background);
            let realtime = a.arrive(Realtime, estimate(0)).unwrap();
            assert!(realtime.admitted);
            realtime.reply_cap
        };
        assert_eq!(cap(alone, POOL - TURN + 1), Some(16));
        assert_eq!(cap(alone, POOL - TURN), None, "one turn's tokens are free");
        // With every mechanism off, background is never held and no reply is capped.
        let off = Lifecycle {
            degrade_max_tokens: None,
            ..alone
        };
        assert_eq!(cap(off, POOL), None);
    }

    #[test]
    fn the_headroom_and_the_throttle_together() {
        let mut a = point(Policy::Lifecycle(FULL));
        assert_eq!(a.set_turns(turns(0, 1)), []);
        // 8,000 cold tokens fit beside one turn's headroom, but their prefill does not fit the window.
        let cold = a.arrive(Background, estimate(8_000)).unwrap();
        assert_eq!(cold.deferred, Some(Deferral::Critical));
        let behind = a.arrive(Background, estimate(2_000)).unwrap();
        assert_eq!(behind.deferred, Some(Deferral::Critical), "it waits behind");
        assert_eq!(a.held_back(), 0);
        // The reply plays and the user speaks again: no window, but the headroom is armed.
        assert_eq!(a.set_turns(turns(1, 0)), [Action::Admit(cold.id)]);
        assert!(a.is_waiting(behind.id));
        assert_eq!(a.held_back(), 2_000);
        assert_eq!(a.set_turns(turns(0, 0)), [Action::Admit(behind.id)]);
    }

    #[test]
    fn with_every_mechanism_off_nothing_is_held_or_capped() {
        let mut a = point(Policy::Lifecycle(Lifecycle {
            headroom: None,
            throttle: None,
            degrade_max_tokens: None,
            ..FULL
        }));
        assert_eq!(a.set_turns(turns(3, 3)), []);
        for _ in 0..3 {
            admitted(&mut a, Background, POOL);
        }
        let realtime = a.arrive(Realtime, estimate(0)).unwrap();
        assert_eq!((realtime.admitted, realtime.reply_cap), (true, None));
    }

    #[test]
    fn the_baselines_hold_nothing_back_for_turns() {
        let mut a = point(static_cap(1));
        admitted(&mut a, Background, 0);
        let waiting = waits(&mut a, Background, 0);
        assert_eq!(a.set_turns(turns(1, 1)), []);
        assert_eq!(a.held_back(), 0);
        let realtime = a.arrive(Realtime, estimate(0)).unwrap();
        assert_eq!((realtime.deferred, realtime.reply_cap), (None, None));
        assert!(a.is_waiting(waiting));
    }

    #[test]
    fn what_is_held_elsewhere_counts_as_this_points_own() {
        let nothing = Held::default();
        // A static cap of 2 with a predecessor that holds 2 background requests: nothing is admitted until it frees
        // one, and then one.
        let mut a = point(static_cap(2));
        let background = |n| Held {
            admitted: [0, 0, n],
            ..nothing
        };
        assert_eq!(a.set_elsewhere(background(2)), []);
        let first = waits(&mut a, Background, 0);
        let second = waits(&mut a, Background, 0);
        assert_eq!(a.set_elsewhere(background(1)), [Action::Admit(first)]);
        assert!(a.is_waiting(second));
        assert_eq!(a.set_elsewhere(nothing), [Action::Admit(second)]);
        // What it holds is reported with what it counts of the other's, for a successor of its own.
        assert_eq!(a.held(), background(2));
        let elsewhere = Held {
            admitted: [1, 0, 3],
            background_tokens: 7,
            realtime_pending: 1,
            turns: turns(2, 1),
        };
        a.set_elsewhere(elsewhere);
        assert_eq!(a.held(), elsewhere + background(2));

        // Flow control's ceilings count every class in flight elsewhere, and shed only what is its own.
        let mut a = point(flow_control(3, 3, 2));
        a.set_elsewhere(Held {
            admitted: [1, 1, 0],
            ..nothing
        });
        waits(&mut a, Background, 0);
        let realtime = admitted(&mut a, Realtime, 0);
        // Three in flight: the realtime ceiling is full, and there is no background request here to shed.
        waits(&mut a, Realtime, 0);
        assert_eq!(a.leave(realtime).len(), 1);

        // A reservation counts the other's tokens, and its rule for a request too large to fit beside the reservation
        // (alone, once no other background request is in flight) counts the other's requests.
        let mut a = point(Policy::TokenReservation {
            pool_tokens: 10_000,
            reserved_tokens: 2_000,
        });
        a.set_elsewhere(Held {
            admitted: [0, 0, 1],
            background_tokens: 7_000,
            ..nothing
        });
        let large = waits(&mut a, Background, 9_000);
        assert_eq!(a.set_elsewhere(nothing), [Action::Admit(large)]);

        // Preempt-resubmit holds background work while a realtime request elsewhere has no first byte.
        let mut a = point(Policy::PreemptResubmit);
        a.set_elsewhere(Held {
            admitted: [1, 0, 0],
            realtime_pending: 1,
            ..nothing
        });
        let held = waits(&mut a, Background, 0);
        assert_eq!(a.set_elsewhere(nothing), [Action::Admit(held)]);
    }

    #[test]
    fn the_lifecycle_policy_keeps_headroom_for_sessions_armed_elsewhere() {
        let mut a = point(Policy::Lifecycle(FULL));
        // Another point's background requests and its armed session: 9,500 tokens and one turn's headroom leave no
        // room for 1,000 more, nor a turn's free for a realtime request, which is degraded as if they were this
        // point's own.
        a.set_elsewhere(Held {
            admitted: [0, 0, 2],
            background_tokens: 9_500,
            turns: turns(1, 0),
            ..Held::default()
        });
        let arrival = a.arrive(Background, estimate(1_000)).unwrap();
        assert_eq!(
            (arrival.admitted, arrival.deferred),
            (false, Some(Deferral::Headroom))
        );
        let realtime = a.arrive(Realtime, estimate(0)).unwrap();
        assert_eq!(realtime.reply_cap, Some(16));
        // A critical window elsewhere opens this point's throttle with its whole budget.
        a.set_elsewhere(Held {
            turns: turns(0, 1),
            ..Held::default()
        });
        assert!(!a.is_waiting(arrival.id), "the headroom is free again");
        // The window's first admission, the request that waited, took part of its 300 ms; 8,000 new tokens fit the
        // headroom, and not the rest of the budget.
        let heavy = a.arrive(Background, estimate(8_000)).unwrap();
        assert_eq!(heavy.deferred, Some(Deferral::Critical));
        assert_eq!(a.held().turns, turns(0, 1));
    }

    #[test]
    fn a_closed_point_refuses_its_waiting_requests_and_admits_nothing_more() {
        let mut a = point(static_cap(1));
        let running = admitted(&mut a, Background, 10);
        let first = waits(&mut a, Background, 20);
        let second = waits(&mut a, Background, 30);
        assert_eq!(a.close(), [first, second]);
        // The admitted one stays until it leaves, which admits nothing: no one waits.
        assert_eq!(a.held().admitted, [0, 0, 1]);
        assert_eq!(a.leave(running), []);
        assert_eq!(a.leave(first), [], "a refused request is no longer held");
        assert_eq!(a.held(), Held::default());
    }
}
