//! What a reload's predecessor hands its successor of the nodes: each node's verdict and every session's placement, so
//! that a reload moves no session and finds its nodes as they were. It goes in the ledger ([`crate::ledger`]).

use std::collections::HashSet;
use std::time::Instant;

use flatshare_proto::{SessionId, SloClass};
use serde::{Deserialize, Serialize};

use super::Nodes;
use super::node::Verdict;
use super::placement::Session;
use crate::auth::Tenants;
use crate::sessions::Key;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Handed {
    pub nodes: Vec<HandedNode>,
    pub sessions: Vec<HandedSession>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct HandedNode {
    pub name: String,
    pub verdict: Verdict,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct HandedSession {
    pub tenant: String,
    pub session: SessionId,
    pub node: String,
    pub class: SloClass,
    pub trusted: bool,
    #[serde(default)]
    pub moved_from: Option<String>,
}

impl Handed {
    /// Keeps the sessions that no line of the ledger named before, and adds them to `named`. Every line repeats the
    /// placements of the ones before it, and the successor may have ended some of those since.
    pub fn keep_new(&mut self, named: &mut HashSet<(String, SessionId)>) {
        self.sessions
            .retain(|placed| named.insert((placed.tenant.clone(), placed.session.clone())));
    }
}

impl Nodes {
    /// What a successor takes over. Tenants and nodes go by name: its configuration may order them differently.
    pub fn hand_over(&self, tenants: &Tenants) -> Handed {
        let name = |node: usize| self.list[node].name.to_string();
        let nodes = self.list.iter().map(|node| HandedNode {
            name: node.name.to_string(),
            verdict: node.verdict(),
        });
        let table = self.table();
        let sessions = table.iter().filter_map(|(key, session)| {
            Some(HandedSession {
                tenant: tenants.all().get(key.tenant)?.name.to_string(),
                session: key.session.clone(),
                node: name(session.node),
                class: session.class,
                trusted: session.trusted,
                moved_from: session.moved_from.map(name),
            })
        });
        Handed {
            nodes: nodes.collect(),
            sessions: sessions.collect(),
        }
    }

    /// Takes over what a predecessor handed: the verdicts of the nodes not judged yet, and the placements of sessions
    /// not placed yet, on nodes and of tenants that this configuration still has.
    pub fn take_over(&self, handed: &Handed, tenants: &Tenants) {
        for node in &handed.nodes {
            if let Some(own) = self.named(&node.name) {
                own.inherit(node.verdict);
            }
        }
        let index = |name: &str| self.named(name).map(|node| node.index);
        let now = Instant::now();
        let mut table = self.table();
        let mut taken = 0;
        for handed in &handed.sessions {
            let (Some(node), Some(tenant)) = (index(&handed.node), tenants.index(&handed.tenant))
            else {
                continue;
            };
            let key = Key {
                tenant,
                session: handed.session.clone(),
            };
            if table.get(&key).is_none() {
                let from = handed.moved_from.as_deref().and_then(index);
                let session = Session::new(node, handed.class, handed.trusted, from, now);
                taken += usize::from(table.place(key, session));
            }
        }
        drop(table);
        if taken > 0 {
            self.table_changed();
            tracing::info!(sessions = taken, "took over the predecessor's placements");
        }
    }
}
