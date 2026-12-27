//! The GPU pool's free queue: which free block the pool reuses next.
//!
//! The pool ([`super::Engine`]) owns reference counts and the prefix-cache map, and the queue only
//! orders the free blocks. A block whose last reference is dropped joins the queue but keeps its
//! contents (and stays a cache hit) until the queue hands it out again.

/// vLLM's `FreeKVCacheBlockQueue`: allocation pops the front; a freed cached block is appended to the
/// back (least recently used first), a freed uncached block is prepended (reused first). The engine
/// frees a request's blocks in reverse order, so the end of a prefix is evicted before its start.
#[derive(Debug)]
pub(super) struct FreeQueue {
    prev: Vec<u32>,
    next: Vec<u32>,
    queued: Vec<bool>,
    len: usize,
}

impl FreeQueue {
    /// All `blocks` free, in index order.
    pub fn new(blocks: u32) -> Self {
        let n = blocks as usize;
        let (head, tail) = (n as u32, n as u32 + 1);
        let mut prev = vec![0; n + 2];
        let mut next = vec![0; n + 2];
        let mut last = head;
        for i in 0..n as u32 {
            next[last as usize] = i;
            prev[i as usize] = last;
            last = i;
        }
        next[last as usize] = tail;
        prev[tail as usize] = last;
        Self {
            prev,
            next,
            queued: vec![true; n],
            len: n,
        }
    }

    /// How many blocks are free.
    pub fn len(&self) -> usize {
        self.len
    }

    /// The block in `slot` lost its last reference. A `cached` one, which holds a full block, stays
    /// hittable and is reused after the others.
    pub fn free(&mut self, slot: u32, cached: bool) {
        let at = if cached {
            self.prev[self.tail() as usize]
        } else {
            self.head()
        };
        self.link_after(at, slot);
    }

    /// The free cached block in `slot` was hit and is in use again.
    pub fn reuse(&mut self, slot: u32) {
        self.unlink(slot);
    }

    /// The free block to allocate next; the pool evicts whatever it caches.
    pub fn take(&mut self) -> u32 {
        let slot = self.next[self.head() as usize];
        assert!(slot != self.tail(), "no free GPU block");
        self.unlink(slot);
        slot
    }

    fn head(&self) -> u32 {
        self.queued.len() as u32
    }

    fn tail(&self) -> u32 {
        self.queued.len() as u32 + 1
    }

    fn link_after(&mut self, at: u32, slot: u32) {
        let after = self.next[at as usize];
        self.next[at as usize] = slot;
        self.prev[slot as usize] = at;
        self.next[slot as usize] = after;
        self.prev[after as usize] = slot;
        self.queued[slot as usize] = true;
        self.len += 1;
    }

    fn unlink(&mut self, slot: u32) {
        debug_assert!(self.queued[slot as usize]);
        let (p, n) = (self.prev[slot as usize], self.next[slot as usize]);
        self.next[p as usize] = n;
        self.prev[n as usize] = p;
        self.queued[slot as usize] = false;
        self.len -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The free blocks from the front (next to be reused) to the back.
    fn order(q: &FreeQueue) -> Vec<u32> {
        let mut out = Vec::new();
        let mut s = q.next[q.head() as usize];
        while s != q.tail() {
            out.push(s);
            s = q.next[s as usize];
        }
        out
    }

    #[test]
    fn uncached_blocks_are_reused_first_and_cached_ones_oldest_first() {
        let mut q = FreeQueue::new(4);
        assert_eq!(order(&q), vec![0, 1, 2, 3]);
        let taken: Vec<u32> = (0..4).map(|_| q.take()).collect();
        assert_eq!((taken, q.len()), (vec![0, 1, 2, 3], 0));
        // A request frees its blocks tail first: 2 (partial, uncached), then 1 and 0 (cached).
        q.free(2, false);
        q.free(1, true);
        q.free(0, true);
        q.free(3, true);
        assert_eq!(order(&q), vec![2, 1, 0, 3]);
        q.reuse(0);
        assert_eq!(order(&q), vec![2, 1, 3]);
        assert_eq!((q.take(), q.take(), q.len()), (2, 1, 1));
    }
}
