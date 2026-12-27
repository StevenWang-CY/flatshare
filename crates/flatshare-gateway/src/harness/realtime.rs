//! The lifecycle policy's view of the realtime sessions: where each one is in its turn, from the lifecycle events its
//! emitter posts and from its own realtime requests. The policy decides by how many sessions are in each phase
//! ([`Turns`]).
//!
//! A session goes `Idle` → `UserSpeaking` (`user_speech_started`) → `Critical` (`user_turn_ended`, or its realtime
//! request if that comes first) → `Playback` (`playback_started`, the reply's first audio) → `Idle`
//! (`playback_ended`). A barge-in (`interrupted`) is the user speaking again, and `session_closed` forgets the session.
//! - **Lost or reordered events.** An event moves its session to the event's phase whatever the phase was, so a lost or
//!   late one costs the phases until the next. Every phase but `Idle` ends after `state_timeout_s`, counted.
//! - **No events.** A session that has posted none follows its realtime requests alone: it is `Critical` while one is
//!   in flight, and forgotten when the last one ends.
//! - **False alarms.** An arming of the headroom is followed if a realtime request of the session arrives before the
//!   session leaves the armed phases. Otherwise it is a false alarm, charged the token-seconds of background work the
//!   headroom held back meanwhile.

use std::time::{Duration, Instant};

use flatshare_core::admission::{Trigger, Turns};
use flatshare_proto::EventKind;

use super::metrics::LifecycleMetrics;
use crate::sessions::{Entry, Key, Sessions};
use crate::types::labels;

labels! {
    /// Where a realtime session is in its turn.
    pub(crate) enum Phase {
        Idle = "idle",
        UserSpeaking = "user_speaking",
        /// From the end of the user's turn, or the realtime request if it comes first, to the reply's first audio.
        Critical = "critical",
        Playback = "playback",
    }
}

impl Phase {
    /// The counts of one session in this phase.
    const fn turns(self) -> Turns {
        Turns {
            speaking: matches!(self, Self::UserSpeaking) as u32,
            critical: matches!(self, Self::Critical) as u32,
        }
    }
}

/// The realtime sessions and how many are in each phase.
#[derive(Debug)]
pub(crate) struct Realtime {
    sessions: Sessions<Turn>,
    /// By [`Phase`].
    counts: [u32; Phase::LABELS.len()],
    /// What arms the headroom; `None` with the headroom off.
    trigger: Option<Trigger>,
    timeout: Duration,
    held: HeldBack,
    metrics: LifecycleMetrics,
}

/// A session's turn.
#[derive(Debug)]
struct Turn {
    /// Whether the session's tenant is trusted.
    trusted: bool,
    phase: Phase,
    /// When an event, a request or a timeout last put it in its phase.
    since: Instant,
    /// Whether the session has posted a lifecycle event; until it does, its realtime requests drive it.
    evented: bool,
    /// Its realtime requests in flight.
    requests: u32,
    /// An arming of the headroom that no realtime request has followed yet: the token-seconds held back when it began.
    armed: Option<f64>,
}

impl Entry for Turn {
    fn trusted(&self) -> bool {
        self.trusted
    }

    fn idle_since(&self) -> Option<Instant> {
        (self.phase == Phase::Idle && self.requests == 0).then_some(self.since)
    }
}

/// The integral over time of the estimated background tokens the headroom holds back.
#[derive(Debug)]
struct HeldBack {
    token_seconds: f64,
    tokens: u64,
    at: Instant,
}

impl HeldBack {
    fn until(&self, now: Instant) -> f64 {
        let held = now.saturating_duration_since(self.at).as_secs_f64();
        self.token_seconds + self.tokens as f64 * held
    }
}

impl Realtime {
    pub fn new(trigger: Option<Trigger>, timeout: Duration, metrics: LifecycleMetrics) -> Self {
        Self {
            sessions: Sessions::default(),
            counts: [0; Phase::LABELS.len()],
            trigger,
            timeout,
            held: HeldBack {
                token_seconds: 0.0,
                tokens: 0,
                at: Instant::now(),
            },
            metrics,
        }
    }

    /// The sessions in each phase the policy acts on.
    pub fn turns(&self) -> Turns {
        Turns {
            speaking: self.counts[Phase::UserSpeaking as usize],
            critical: self.counts[Phase::Critical as usize],
        }
    }

    /// From `now` on, the headroom holds back `tokens` of background work.
    pub fn held_back(&mut self, now: Instant, tokens: u64) {
        self.held = HeldBack {
            token_seconds: self.held.until(now),
            tokens,
            at: now,
        };
    }

    /// A lifecycle event of a session, of a `trusted` tenant or not.
    pub fn event(&mut self, key: &Key, trusted: bool, kind: &EventKind, now: Instant) {
        let phase = match kind {
            EventKind::UserSpeechStarted | EventKind::Interrupted { .. } => Phase::UserSpeaking,
            EventKind::UserTurnEnded => Phase::Critical,
            EventKind::PlaybackStarted => Phase::Playback,
            EventKind::PlaybackEnded { .. } => Phase::Idle,
            EventKind::SessionClosed => return self.forget(key, now),
            // The agents' events.
            EventKind::TurnStarted
            | EventKind::TurnFinished { .. }
            | EventKind::ToolWaitStarted { .. }
            | EventKind::ToolWaitEnded { .. } => return,
        };
        if let Some(turn) = self.follow(key, trusted, now) {
            turn.evented = true;
            self.enter(key, phase, now);
        }
    }

    /// A realtime request of a session, of a `trusted` tenant or not, arrived: the session is in its critical window,
    /// and an arming of the headroom is followed.
    pub fn request_started(&mut self, key: &Key, trusted: bool, now: Instant) {
        let Some(turn) = self.follow(key, trusted, now) else {
            return;
        };
        turn.requests += 1;
        self.enter(key, Phase::Critical, now);
        if let Some(turn) = self.sessions.get_mut(key) {
            turn.armed = None;
        }
    }

    /// A realtime request of a session ended.
    pub fn request_ended(&mut self, key: &Key, now: Instant) {
        let Some(turn) = self.sessions.get_mut(key) else {
            return;
        };
        turn.requests = turn.requests.saturating_sub(1);
        if !turn.evented && turn.requests == 0 {
            self.forget(key, now);
        }
    }

    /// Ends the phases that lasted `state_timeout_s`, and returns when the next one will.
    pub fn expire(&mut self, now: Instant) -> Option<Instant> {
        let timeout = self.timeout;
        let ended: Vec<(Key, Phase)> = self
            .sessions
            .iter()
            .filter(|(_, turn)| turn.phase != Phase::Idle && now >= turn.since + timeout)
            .map(|(key, turn)| (key.clone(), turn.phase))
            .collect();
        for (key, phase) in ended {
            self.metrics.state_timeout(phase);
            self.enter(&key, Phase::Idle, now);
        }
        self.sessions
            .iter()
            .filter(|(_, turn)| turn.phase != Phase::Idle)
            .map(|(_, turn)| turn.since + timeout)
            .min()
    }

    /// The session's turn, followed from `Idle` if it was not yet; `None` if the table has no room for the session.
    fn follow(&mut self, key: &Key, trusted: bool, now: Instant) -> Option<&mut Turn> {
        if self.sessions.get(key).is_none() {
            let turn = Turn {
                trusted,
                phase: Phase::Idle,
                since: now,
                evented: false,
                requests: 0,
                armed: None,
            };
            let forgotten = self.sessions.insert(key.clone(), turn).ok()?;
            self.count(Phase::Idle, 1);
            if let Some(idle) = forgotten {
                self.count(idle.phase, -1);
            }
        }
        self.sessions.get_mut(key)
    }

    /// Moves a followed session to `phase`, or confirms it there. An arming that ends here is a false alarm.
    fn enter(&mut self, key: &Key, phase: Phase, now: Instant) {
        let Some(turn) = self.sessions.get_mut(key) else {
            return;
        };
        let was = std::mem::replace(&mut turn.phase, phase);
        turn.since = now;
        let armed = |phase: Phase| self.trigger.is_some_and(|t| t.armed(phase.turns()) > 0);
        match (armed(was), armed(phase)) {
            (false, true) => turn.armed = Some(self.held.until(now)),
            (true, false) => {
                if let Some(at) = turn.armed.take() {
                    self.metrics.false_alarm(self.held.until(now) - at);
                }
            }
            _ => {}
        }
        self.count(was, -1);
        self.count(phase, 1);
    }

    /// Stops following a session. An arming it leaves unfollowed is a false alarm.
    fn forget(&mut self, key: &Key, now: Instant) {
        let Some(turn) = self.sessions.remove(key) else {
            return;
        };
        if let Some(at) = turn.armed {
            self.metrics.false_alarm(self.held.until(now) - at);
        }
        self.count(turn.phase, -1);
    }

    fn count(&mut self, phase: Phase, change: i32) {
        let count = &mut self.counts[phase as usize];
        *count = count.saturating_add_signed(change);
        self.metrics.realtime_sessions[phase as usize].set(i64::from(*count));
    }
}

#[cfg(test)]
mod tests {
    use EventKind::*;
    use flatshare_proto::SessionId;
    use prometheus_client::registry::Registry;

    use super::*;
    use crate::sessions::SESSIONS;

    /// A trusted tenant's sessions, by their ids.
    struct Tracker(Realtime);

    impl Tracker {
        fn new(trigger: Option<Trigger>) -> Self {
            let metrics = LifecycleMetrics::new(&mut Registry::default());
            Self(Realtime::new(trigger, Duration::from_secs(10), metrics))
        }

        fn event(&mut self, session: &str, kind: EventKind, now: Instant) {
            self.0.event(&key(session), true, &kind, now);
        }

        fn request_started(&mut self, session: &str, now: Instant) {
            self.0.request_started(&key(session), true, now);
        }

        fn request_ended(&mut self, session: &str, now: Instant) {
            self.0.request_ended(&key(session), now);
        }

        /// The sessions speaking, and those in their critical window.
        fn turns(&self) -> (u32, u32) {
            let turns = self.0.turns();
            (turns.speaking, turns.critical)
        }

        fn false_alarms(&self) -> u64 {
            self.0.metrics.false_alarms.get()
        }
    }

    fn key(session: &str) -> Key {
        Key {
            tenant: 0,
            session: SessionId::new(session).unwrap(),
        }
    }

    #[test]
    fn a_turn_goes_through_its_phases_and_back_to_idle() {
        let (mut rt, t0) = (Tracker::new(Some(Trigger::Onset)), Instant::now());
        rt.event("s", UserSpeechStarted, t0);
        assert_eq!(rt.turns(), (1, 0));
        rt.event("s", UserTurnEnded, t0);
        assert_eq!(rt.turns(), (0, 1));
        // A session with events leaves its window at its first audio, not at its request's end.
        rt.request_started("s", t0);
        rt.request_ended("s", t0);
        assert_eq!(rt.turns(), (0, 1));
        rt.event("s", PlaybackStarted, t0);
        assert_eq!(rt.turns(), (0, 0));
        // A barge-in is the user speaking.
        rt.event("s", Interrupted { played_ms: 900 }, t0);
        assert_eq!((rt.turns(), rt.false_alarms()), ((1, 0), 0));
        // The speaking user's arming, which no request followed, ends with the session.
        rt.event("s", SessionClosed, t0);
        assert_eq!((rt.turns(), rt.false_alarms()), ((0, 0), 1));
        assert_eq!((rt.0.sessions.len(), rt.0.counts), (0, [0; 4]));
    }

    #[test]
    fn a_session_without_events_follows_its_requests() {
        let (mut rt, t0) = (Tracker::new(Some(Trigger::Onset)), Instant::now());
        rt.request_started("s", t0);
        rt.request_started("s", t0);
        rt.request_ended("s", t0);
        assert_eq!(rt.turns(), (0, 1), "one request is still in flight");
        rt.request_ended("s", t0);
        assert_eq!((rt.turns(), rt.0.sessions.len()), ((0, 0), 0));
        assert_eq!(rt.false_alarms(), 0);
    }

    #[test]
    fn every_phase_but_idle_times_out() {
        let (mut rt, t0) = (Tracker::new(Some(Trigger::Onset)), Instant::now());
        let at = |s: u64| t0 + Duration::from_secs(s);
        rt.event("a", UserTurnEnded, t0);
        rt.event("b", PlaybackStarted, at(4));
        assert_eq!(rt.0.expire(t0), Some(at(10)));
        // A lost playback_started: the window ends at the timeout, counted, and so does its arming.
        assert_eq!(rt.0.expire(at(10)), Some(at(14)));
        assert_eq!((rt.turns(), rt.false_alarms()), ((0, 0), 1));
        assert_eq!(rt.0.expire(at(14)), None);
        let [speaking, critical, playback] = rt.0.metrics.state_timeouts.each_ref();
        assert_eq!((speaking.get(), critical.get(), playback.get()), (0, 1, 1));
        // An event confirms a phase, and its timeout starts again.
        rt.event("a", UserSpeechStarted, at(20));
        rt.event("a", UserSpeechStarted, at(25));
        assert_eq!(rt.0.expire(at(30)), Some(at(35)));
    }

    #[test]
    fn events_move_a_session_whatever_its_phase() {
        let (mut rt, t0) = (Tracker::new(Some(Trigger::Onset)), Instant::now());
        // The onset was lost: the end of the turn still opens the window, and a late playback_ended ends it.
        rt.event("s", UserTurnEnded, t0);
        assert_eq!(rt.turns(), (0, 1));
        rt.event("s", PlaybackEnded { played_ms: 2_000 }, t0);
        assert_eq!(rt.turns(), (0, 0));
        // The agents' events change nothing.
        rt.event("agent", TurnStarted, t0);
        assert_eq!((rt.0.counts, rt.0.sessions.len()), ([1, 0, 0, 0], 1));
    }

    #[test]
    fn a_false_alarm_is_charged_what_the_headroom_held_back_meanwhile() {
        let (mut rt, t0) = (Tracker::new(Some(Trigger::Onset)), Instant::now());
        let at = |s: u64| t0 + Duration::from_secs(s);
        rt.0.held_back(t0, 0);
        rt.event("noise", UserSpeechStarted, at(1));
        rt.0.held_back(at(2), 1_000);
        // A real turn armed meanwhile is followed by its request.
        rt.event("turn", UserSpeechStarted, at(2));
        rt.request_started("turn", at(3));
        rt.0.held_back(at(4), 0);
        // The noise's arming times out: 1,000 tokens held back for 2 s.
        rt.0.expire(at(11));
        let token_seconds = rt.0.metrics.false_alarm_token_seconds.get();
        assert_eq!(rt.false_alarms(), 1);
        assert!((token_seconds - 2_000.0).abs() < 1e-6, "{token_seconds}");
    }

    #[test]
    fn the_request_trigger_arms_only_the_critical_window() {
        let (mut rt, t0) = (Tracker::new(Some(Trigger::Request)), Instant::now());
        rt.event("s", UserSpeechStarted, t0);
        rt.event("s", PlaybackStarted, t0);
        assert_eq!(rt.false_alarms(), 0, "speech alone arms nothing");
        // An end of turn that no request follows is one.
        rt.event("s", UserTurnEnded, t0);
        rt.event("s", UserSpeechStarted, t0);
        assert_eq!(rt.false_alarms(), 1);
        // Without the headroom nothing is armed.
        let mut rt = Tracker::new(None);
        rt.event("s", UserTurnEnded, t0);
        rt.event("s", SessionClosed, t0);
        assert_eq!(rt.false_alarms(), 0);
    }

    #[test]
    fn a_new_session_takes_the_place_of_an_idle_one_in_a_full_table() {
        let (mut rt, t0) = (Tracker::new(Some(Trigger::Onset)), Instant::now());
        let at = |n: usize| t0 + Duration::from_millis(n as u64);
        rt.event("speaking", UserSpeechStarted, t0);
        for n in 1..SESSIONS {
            rt.event(&format!("s-{n}"), PlaybackEnded { played_ms: 0 }, at(n));
        }
        rt.event("new", UserTurnEnded, at(SESSIONS));
        // The speaking session, heard from first, is in its turn: s-1 is the one idle longest.
        assert!(rt.0.sessions.get(&key("s-1")).is_none());
        let idle = SESSIONS as u32 - 2;
        assert_eq!(
            (rt.0.sessions.len(), rt.0.counts),
            (SESSIONS, [idle, 1, 1, 0])
        );
    }
}
