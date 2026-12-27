//! The CPU tier: what vLLM's OffloadingConnector keeps in host RAM, under vLLM 0.32's
//! `LRUCachePolicy`.
//!
//! The connector writes every full block a request computes through to the tier (prompt and, with
//! `offload_prompt_only: false`, output), offering blocks the tier already holds as reuses. A store
//! may evict, but never one of the blocks it offers; when the tier cannot make room, vLLM stores
//! nothing. A block becomes most recent when it is stored and when a request that loaded or offered
//! it finishes. At a finish the request's blocks are refreshed in reverse, so the start of its prefix
//! is the most recent and the end is evicted first. To the tier a load takes no time, so it pins no
//! block.

use crate::prefix::{BlockId, IdMap, IdSet};

/// What one store did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct StoreOutcome {
    pub stored: usize,
    pub evicted: usize,
}

/// The blocks the tier holds, evicted in the order of their last use.
#[derive(Debug)]
pub(super) struct CpuTier {
    capacity: usize,
    recency: Recency,
    /// Each held block's node in `recency`.
    nodes: IdMap<u32>,
}

impl CpuTier {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            recency: Recency::new(),
            nodes: IdMap::default(),
        }
    }

    pub fn contains(&self, id: BlockId) -> bool {
        self.nodes.contains_key(&id)
    }

    /// Stores the blocks of `offer`, in prefix order, that the tier does not hold, evicting the least
    /// recent of the others as needed. `None` when it cannot make room: nothing is stored.
    pub fn store(&mut self, offer: &[BlockId]) -> Option<StoreOutcome> {
        let new = offer.iter().filter(|&&id| !self.contains(id)).count();
        if new == 0 {
            return Some(StoreOutcome::default());
        }
        let need = (self.nodes.len() + new).saturating_sub(self.capacity);
        let mut victims = Vec::with_capacity(need);
        if need > 0 {
            let offered: IdSet = offer.iter().copied().collect();
            let evictable = |&(_, id): &(u32, BlockId)| !offered.contains(&id);
            victims.extend(self.recency.oldest_first().filter(evictable).take(need));
            if victims.len() < need {
                return None;
            }
        }
        for &(node, id) in &victims {
            self.recency.remove(node);
            self.nodes.remove(&id);
        }
        for &id in offer {
            if !self.contains(id) {
                self.nodes.insert(id, self.recency.push(id));
            }
        }
        Some(StoreOutcome {
            stored: new,
            evicted: victims.len(),
        })
    }

    /// A request finished that loaded or offered `ids`, in prefix order.
    pub fn refresh(&mut self, ids: &[BlockId]) {
        for id in ids.iter().rev() {
            if let Some(&node) = self.nodes.get(id) {
                self.recency.touch(node);
            }
        }
    }
}

/// Blocks in the order of their last use: a doubly linked list over a node arena, from the newest to
/// the oldest. Node [`END`] is both ends, with the newest after it and the oldest before it.
#[derive(Debug)]
struct Recency {
    prev: Vec<u32>,
    next: Vec<u32>,
    id: Vec<BlockId>,
    /// Nodes out of the list, to use again.
    spare: Vec<u32>,
}

const END: u32 = 0;

impl Recency {
    fn new() -> Self {
        Self {
            prev: vec![END],
            next: vec![END],
            id: vec![0],
            spare: Vec::new(),
        }
    }

    /// Adds `id` as the newest and returns its node.
    fn push(&mut self, id: BlockId) -> u32 {
        let node = self.spare.pop().unwrap_or_else(|| {
            self.prev.push(END);
            self.next.push(END);
            self.id.push(id);
            self.id.len() as u32 - 1
        });
        self.id[node as usize] = id;
        self.link_newest(node);
        node
    }

    /// Makes `node` the newest.
    fn touch(&mut self, node: u32) {
        self.unlink(node);
        self.link_newest(node);
    }

    fn remove(&mut self, node: u32) {
        self.unlink(node);
        self.spare.push(node);
    }

    /// Every node and its block, from the oldest to the newest.
    fn oldest_first(&self) -> impl Iterator<Item = (u32, BlockId)> {
        let newer = |&node: &u32| Some(self.prev[node as usize]);
        std::iter::successors(newer(&END), newer)
            .take_while(|&node| node != END)
            .map(|node| (node, self.id[node as usize]))
    }

    fn link_newest(&mut self, node: u32) {
        let second = self.next[END as usize];
        self.next[END as usize] = node;
        self.prev[node as usize] = END;
        self.next[node as usize] = second;
        self.prev[second as usize] = node;
    }

    fn unlink(&mut self, node: u32) {
        let (p, n) = (self.prev[node as usize], self.next[node as usize]);
        self.next[p as usize] = n;
        self.prev[n as usize] = p;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn oldest_first(tier: &CpuTier) -> Vec<BlockId> {
        tier.recency.oldest_first().map(|(_, id)| id).collect()
    }

    #[test]
    fn a_finished_prefix_is_evicted_from_its_end() {
        let mut t = CpuTier::new(4);
        t.store(&[1, 2, 3]).unwrap();
        assert_eq!(oldest_first(&t), [1, 2, 3]);
        t.refresh(&[1, 2, 3]);
        assert_eq!(
            oldest_first(&t),
            [3, 2, 1],
            "the start of the prefix is the most recent"
        );
        // Storing two more evicts the least recent: the end of the old prefix.
        let out = t.store(&[1, 7, 8]).unwrap();
        assert_eq!(
            out,
            StoreOutcome {
                stored: 2,
                evicted: 1
            }
        );
        assert_eq!(oldest_first(&t), [2, 1, 7, 8]);
        assert_eq!(t.nodes.len(), 4);
    }

    #[test]
    fn a_store_never_evicts_what_it_offers() {
        let mut t = CpuTier::new(2);
        t.store(&[1, 2]).unwrap();
        // Offering both held blocks and a new one leaves nothing evictable.
        assert_eq!(t.store(&[1, 2, 3]), None);
        assert_eq!(oldest_first(&t), [1, 2]);
        // Another prompt's block takes the place of the least recent.
        t.store(&[2, 3]).unwrap();
        assert_eq!(oldest_first(&t), [2, 3]);
    }
}
