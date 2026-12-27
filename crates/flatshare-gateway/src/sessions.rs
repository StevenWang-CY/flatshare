//! A bounded table of what the gateway remembers of its sessions: the node each is placed on ([`crate::nodes`]), its
//! last usage or its turn ([`crate::harness`]).
//!
//! It holds at most [`SESSIONS`], whatever clients send: a new session that finds it full takes the place of the one
//! idle longest, and finds none only while every session is in use. The sessions of untrusted tenants, which each of
//! their requests may name anew, take at most half of it, so that a flood of them cannot make the gateway forget the
//! trusted tenants' sessions.

use std::collections::HashMap;
use std::time::Instant;

use flatshare_proto::SessionId;

use crate::auth::Tenant;

/// Sessions remembered at most, a bound on what clients can make the gateway hold.
pub(crate) const SESSIONS: usize = 4096;

/// A session: two tenants that name the same session id have one each.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    /// Its tenant's index in the configuration.
    pub tenant: usize,
    pub session: SessionId,
}

impl Key {
    pub fn new(tenant: &Tenant, session: &SessionId) -> Self {
        Self {
            tenant: tenant.index,
            session: session.clone(),
        }
    }
}

/// What a table remembers of a session.
pub(crate) trait Entry {
    /// Whether the session's tenant is trusted.
    fn trusted(&self) -> bool;

    /// Since when the session is idle; `None` while it is in use, which keeps it remembered.
    fn idle_since(&self) -> Option<Instant>;
}

/// Every session that could make room for a new one is in use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Full;

#[derive(Debug)]
pub(crate) struct Sessions<E> {
    entries: HashMap<Key, E>,
    /// The sessions of untrusted tenants.
    untrusted: usize,
}

impl<E> Default for Sessions<E> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            untrusted: 0,
        }
    }
}

impl<E: Entry> Sessions<E> {
    pub fn get(&self, key: &Key) -> Option<&E> {
        self.entries.get(key)
    }

    pub fn get_mut(&mut self, key: &Key) -> Option<&mut E> {
        self.entries.get_mut(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&Key, &E)> {
        self.entries.iter()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn remove(&mut self, key: &Key) -> Option<E> {
        let entry = self.entries.remove(key)?;
        self.untrusted -= usize::from(!entry.trusted());
        Some(entry)
    }

    /// Remembers a session, in place of what the table held of it. A full table first forgets the session idle longest,
    /// and so does the untrusted tenants' half, one of its own, for a session of theirs: that session is returned.
    pub fn insert(&mut self, key: Key, entry: E) -> Result<Option<E>, Full> {
        self.remove(&key);
        let untrusted_full = !entry.trusted() && self.untrusted >= SESSIONS / 2;
        let mut forgotten = None;
        if untrusted_full || self.entries.len() >= SESSIONS {
            let (_, idlest) = self
                .entries
                .iter()
                .filter(|(_, held)| !(untrusted_full && held.trusted()))
                .filter_map(|(key, held)| Some((held.idle_since()?, key)))
                .min_by_key(|(since, _)| *since)
                .ok_or(Full)?;
            let idlest = idlest.clone();
            forgotten = self.remove(&idlest);
        }
        self.untrusted += usize::from(!entry.trusted());
        self.entries.insert(key, entry);
        Ok(forgotten)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// A session: whether its tenant is trusted, and since when it is idle.
    #[derive(Debug, PartialEq)]
    struct Session(bool, Option<Instant>);

    impl Entry for Session {
        fn trusted(&self) -> bool {
            self.0
        }

        fn idle_since(&self) -> Option<Instant> {
            self.1
        }
    }

    fn key(id: impl std::fmt::Display) -> Key {
        Key {
            tenant: 0,
            session: SessionId::new(id.to_string()).unwrap(),
        }
    }

    #[test]
    fn a_full_table_forgets_the_session_idle_longest_and_never_one_in_use() {
        let (mut table, t0) = (Sessions::default(), Instant::now());
        let at = |n: usize| Some(t0 + Duration::from_millis(n as u64));
        // s-0 is in use, so s-1 is the one idle longest.
        for n in 0..SESSIONS {
            let idle = if n == 0 { None } else { at(n) };
            let held = table.insert(key(format!("s-{n}")), Session(true, idle));
            assert_eq!(held, Ok(None));
        }
        let new = table.insert(key("new"), Session(true, None));
        assert_eq!(new, Ok(Some(Session(true, at(1)))));
        assert_eq!(table.len(), SESSIONS);
        assert!(table.get(&key("s-0")).is_some() && table.get(&key("s-1")).is_none());
        // With every session in use, a new one finds no room until one ends.
        for n in 2..SESSIONS {
            table.get_mut(&key(format!("s-{n}"))).unwrap().1 = None;
        }
        assert_eq!(table.insert(key("newer"), Session(true, None)), Err(Full));
        table.remove(&key("s-0"));
        assert_eq!(table.insert(key("newer"), Session(true, None)), Ok(None));
    }

    #[test]
    fn untrusted_sessions_take_at_most_half_the_table() {
        let (mut table, t0) = (Sessions::default(), Instant::now());
        let at = |n: usize| Some(t0 + Duration::from_millis(n as u64));
        // The trusted sessions, idle longer than any of the flood's, half the table but one.
        for n in 1..SESSIONS / 2 {
            table
                .insert(key(format!("t-{n}")), Session(true, at(0)))
                .unwrap();
        }
        // A flood of untrusted sessions, twice the table: from half the table on they take each other's places.
        for n in 0..2 * SESSIONS {
            let forgotten = table
                .insert(key(format!("u-{n}")), Session(false, at(n + 1)))
                .unwrap();
            assert_eq!(forgotten.is_some(), n >= SESSIONS / 2, "u-{n}");
        }
        assert_eq!((table.len(), table.untrusted), (SESSIONS - 1, SESSIONS / 2));
        let trusted = table.iter().filter(|(_, held)| held.trusted()).count();
        assert_eq!(trusted, SESSIONS / 2 - 1);
        // A trusted session takes the free place, and the next the place of the session idle longest, whosever it is.
        for id in ["late", "later"] {
            table
                .insert(key(id), Session(true, at(9 * SESSIONS)))
                .unwrap();
        }
        assert_eq!((table.len(), table.untrusted), (SESSIONS, SESSIONS / 2));
    }

    #[test]
    fn two_tenants_that_name_one_session_have_a_session_each() {
        let mut table = Sessions::default();
        table.insert(key("s"), Session(true, None)).unwrap();
        let other = Key {
            tenant: 1,
            ..key("s")
        };
        assert!(table.get(&other).is_none());
        table.insert(other.clone(), Session(true, None)).unwrap();
        table.remove(&other);
        assert!(table.get(&key("s")).is_some());
    }
}
