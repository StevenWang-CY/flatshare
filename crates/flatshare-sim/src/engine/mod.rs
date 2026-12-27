//! The engine cache model: vLLM 0.32's GPU prefix cache beside the OffloadingConnector CPU tier.
//!
//! - **GPU pool.** A fixed number of blocks, one of them vLLM's reserved null block. A request takes
//!   the longest prefix of its full prompt blocks that the pool caches, at most `⌊(L − 1) / B⌋`
//!   blocks: vLLM always computes the last prompt token. Blocks of running requests are pinned
//!   (reference counted, shared between requests with a common prefix). A finished request's blocks
//!   are freed in reverse order: cached blocks join the back of the free queue, so the end of a prefix
//!   is reused before its start, and the partial last block joins the front. A block recomputed while
//!   a copy is cached (the last block of a fully cached prompt, or one past a gap in a cached prefix)
//!   is cached a second time, as vLLM keeps every block per hash; a hit takes a copy that running
//!   requests already pin when there is one.
//! - **CPU tier.** After the GPU hit, the tier extends it with the following blocks it holds (up to
//!   every full prompt block); they are restored into newly allocated GPU blocks. Every full block a
//!   request holds at its end, prompt and output, is offered to the tier (write-through,
//!   `offload_prompt_only: false`), from the start of the prompt, or, when the request restored blocks
//!   from the tier, from after them (vLLM's chunk-level store index).
//! - **Admission.** A request needs blocks for `L + out − 1` tokens, and is handed back when the pool
//!   cannot supply them without touching pinned blocks. It reserves this whole footprint at admission,
//!   so a running request never needs to be preempted.

mod cpu;
mod gpu;

use flatshare_core::{KvGeometry, TierCapacity};
use serde::Serialize;

use self::cpu::CpuTier;
use self::gpu::FreeQueue;
use crate::prefix::{BlockId, IdMap, UNIQUE_BIT};

/// The KV the engine caches: Qwen3-4B's, 144 KiB a token, in vLLM's 16-token blocks.
pub const KV: KvGeometry = KvGeometry::QWEN3_4B_BF16;

const NO_BLOCK: BlockId = u64::MAX;

/// One request as the engine sees it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EngineRequest {
    /// Identities of the full prompt blocks, in order.
    pub prompt: Vec<BlockId>,
    pub prompt_tokens: u64,
    /// Decode length, at least 1.
    pub output_tokens: u64,
}

impl EngineRequest {
    /// The KV it holds at its end, in tokens: every one but the last output token's.
    fn kv_tokens(&self) -> u64 {
        self.prompt_tokens + self.output_tokens.max(1) - 1
    }
}

/// Where a prompt's tokens come from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptSources {
    /// Found in the GPU's prefix cache.
    pub gpu: u64,
    /// Restored from the CPU tier.
    pub cpu: u64,
    /// Computed.
    pub computed: u64,
}

/// Where an admitted request's prompt came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Admission {
    pub sources: PromptSources,
    /// GPU-hit blocks.
    pub gpu_blocks: u32,
    /// Blocks restored from the CPU tier.
    pub cpu_blocks: u32,
}

/// Counters over a whole run, warmup included.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct EngineStats {
    pub admitted: u64,
    /// Requests that had to wait for free blocks.
    pub stalls: u64,
    /// Cached GPU blocks overwritten by a new allocation.
    pub gpu_evictions: u64,
    pub cpu_evictions: u64,
    /// Blocks written to the CPU tier.
    pub cpu_stored_blocks: u64,
    /// Offers the CPU tier could not make room for.
    pub cpu_store_failures: u64,
    pub restored_blocks: u64,
    pub peak_pinned_blocks: usize,
    /// Requests whose footprint exceeds the whole pool. No engine admits them (vLLM refuses to
    /// start when `max_model_len` exceeds its pool), so they are dropped.
    pub oversized: u64,
    /// Engine steps the step loop ran, the tokens they computed, and their total duration.
    pub steps: u64,
    pub step_tokens: u64,
    pub step_ns: u64,
}

#[derive(Debug)]
struct Running {
    slots: Vec<u32>,
    prompt: Vec<BlockId>,
    gpu_blocks: usize,
    cpu_blocks: usize,
    full_blocks: usize,
}

/// The GPU pool and the optional CPU tier.
#[derive(Debug)]
pub struct Engine {
    refs: Vec<u32>,
    ids: Vec<BlockId>,
    /// The cached copy of each block that hits take, and its other copies.
    cached: IdMap<u32>,
    copies: IdMap<Vec<u32>>,
    free: FreeQueue,
    cpu: Option<CpuTier>,
    running: IdMap<Running>,
    next_unique: u64,
    pinned: usize,
    pub stats: EngineStats,
}

impl Engine {
    /// A cold engine of `capacity`, whose GPU blocks are vLLM's `num_gpu_blocks`: the null block among
    /// them.
    pub fn new(capacity: TierCapacity) -> Self {
        let usable = capacity.gpu_blocks.saturating_sub(1).max(1) as u32;
        let cpu_blocks = capacity.cpu_blocks as usize;
        Self {
            refs: vec![0; usable as usize],
            ids: vec![NO_BLOCK; usable as usize],
            cached: IdMap::default(),
            copies: IdMap::default(),
            free: FreeQueue::new(usable),
            cpu: (cpu_blocks > 0).then(|| CpuTier::new(cpu_blocks)),
            running: IdMap::default(),
            next_unique: 0,
            pinned: 0,
            stats: EngineStats::default(),
        }
    }

    /// GPU blocks that can hold KV (vLLM's pool minus the null block).
    pub fn gpu_capacity(&self) -> usize {
        self.refs.len()
    }

    /// Whether `req` needs more blocks than the whole pool; such a request is counted in
    /// [`EngineStats::oversized`].
    pub fn reject_oversized(&mut self, req: &EngineRequest) -> bool {
        let oversized = req.kv_tokens().div_ceil(KV.block_tokens) > self.gpu_capacity() as u64;
        self.stats.oversized += u64::from(oversized);
        oversized
    }

    /// The tokens of `req` that either tier holds now, its cached prefix, as [`Engine::admit`] would
    /// find them.
    pub fn cached_tokens(&self, req: &EngineRequest) -> u64 {
        let (_, cached) = self.lookup(req);
        cached as u64 * KV.block_tokens
    }

    /// Admits `req` if its blocks fit now, and hands it back otherwise. The caller rejects oversized
    /// requests first.
    pub fn admit(&mut self, id: u64, req: EngineRequest) -> Result<Admission, EngineRequest> {
        let bt = KV.block_tokens;
        let full = req.prompt.len();
        let kv_tokens = req.kv_tokens();
        let total_blocks = kv_tokens.div_ceil(bt) as usize;
        let full_blocks = (kv_tokens / bt) as usize;
        let (g, c) = self.lookup(&req);
        let free_hits = req.prompt[..g]
            .iter()
            .filter(|&&b| self.refs[self.hit_slot(b) as usize] == 0)
            .count();
        if total_blocks - g > self.free.len() - free_hits {
            return Err(req);
        }

        self.stats.admitted += 1;
        let mut slots = Vec::with_capacity(total_blocks);
        for &b in &req.prompt[..g] {
            slots.push(self.pin(b));
        }
        for j in g..total_blocks {
            let slot = self.allocate();
            if j < full {
                self.cache(slot, req.prompt[j]);
            } else if j < full_blocks {
                self.next_unique += 1;
                self.ids[slot as usize] = UNIQUE_BIT | self.next_unique;
            } else {
                self.ids[slot as usize] = NO_BLOCK;
            }
            slots.push(slot);
        }
        self.stats.peak_pinned_blocks = self.stats.peak_pinned_blocks.max(self.pinned);
        self.stats.restored_blocks += (c - g) as u64;
        let gpu_tokens = g as u64 * bt;
        let cpu_tokens = (c - g) as u64 * bt;
        let admission = Admission {
            sources: PromptSources {
                gpu: gpu_tokens,
                cpu: cpu_tokens,
                computed: req.prompt_tokens - gpu_tokens - cpu_tokens,
            },
            gpu_blocks: g as u32,
            cpu_blocks: (c - g) as u32,
        };
        self.running.insert(
            id,
            Running {
                slots,
                prompt: req.prompt,
                gpu_blocks: g,
                cpu_blocks: c - g,
                full_blocks,
            },
        );
        Ok(admission)
    }

    /// Ends request `id`: writes its blocks through to the CPU tier and frees its GPU blocks.
    pub fn finish(&mut self, id: u64) {
        let run = self
            .running
            .remove(&id)
            .expect("finish of a request that is not running");
        if let Some(cpu) = &mut self.cpu {
            let restored = run.gpu_blocks..run.gpu_blocks + run.cpu_blocks;
            let from = if restored.is_empty() { 0 } else { restored.end };
            let output = &run.slots[run.prompt.len()..run.full_blocks];
            let mut offer = run.prompt[from..].to_vec();
            offer.extend(output.iter().map(|&slot| self.ids[slot as usize]));
            match cpu.store(&offer) {
                Some(out) => {
                    self.stats.cpu_stored_blocks += out.stored as u64;
                    self.stats.cpu_evictions += out.evicted as u64;
                }
                None => self.stats.cpu_store_failures += 1,
            }
            let mut used = run.prompt[restored].to_vec();
            used.extend(offer);
            cpu.refresh(&used);
        }
        for &slot in run.slots.iter().rev() {
            self.unpin(slot);
        }
    }

    /// How many of `req`'s first blocks the pool serves, and how far the CPU tier extends them.
    fn lookup(&self, req: &EngineRequest) -> (usize, usize) {
        let whole = req.prompt_tokens.saturating_sub(1) / KV.block_tokens;
        let max_hit = req.prompt.len().min(whole as usize);
        let mut g = 0;
        while g < max_hit && self.cached.contains_key(&req.prompt[g]) {
            g += 1;
        }
        let mut c = g;
        if let Some(cpu) = &self.cpu {
            while c < req.prompt.len() && cpu.contains(req.prompt[c]) {
                c += 1;
            }
        }
        (g, c)
    }

    /// Takes a reference to the copy of cached block `b` a hit takes.
    fn pin(&mut self, b: BlockId) -> u32 {
        let slot = self.hit_slot(b);
        if self.refs[slot as usize] == 0 {
            self.free.reuse(slot);
            self.pinned += 1;
        }
        self.refs[slot as usize] += 1;
        slot
    }

    fn unpin(&mut self, slot: u32) {
        let s = slot as usize;
        self.refs[s] -= 1;
        if self.refs[s] == 0 {
            self.pinned -= 1;
            self.free.free(slot, self.ids[s] != NO_BLOCK);
        }
    }

    /// Takes the free block that is next to be reused, pinned, evicting what it cached.
    fn allocate(&mut self) -> u32 {
        let slot = self.free.take();
        let old = self.ids[slot as usize];
        if old != NO_BLOCK {
            self.stats.gpu_evictions += 1;
            self.forget(slot, old);
        }
        self.refs[slot as usize] = 1;
        self.pinned += 1;
        slot
    }

    /// `slot` holds prompt block `b`: a hit takes it, or another copy running requests pin.
    fn cache(&mut self, slot: u32, b: BlockId) {
        if let Some(&primary) = self.cached.get(&b) {
            debug_assert_ne!(primary, slot);
            self.copies.entry(b).or_default().push(slot);
        } else {
            self.cached.insert(b, slot);
        }
        self.ids[slot as usize] = b;
    }

    /// The copy of cached block `b` a hit takes: one that running requests pin if there is one, so
    /// a hit on a running request's prefix never takes a free block.
    fn hit_slot(&self, b: BlockId) -> u32 {
        let primary = self.cached[&b];
        if self.refs[primary as usize] > 0 {
            return primary;
        }
        self.copies
            .get(&b)
            .and_then(|others| others.iter().copied().find(|&s| self.refs[s as usize] > 0))
            .unwrap_or(primary)
    }

    /// `slot` no longer holds block `b`.
    fn forget(&mut self, slot: u32, b: BlockId) {
        let Some(others) = self.copies.get_mut(&b) else {
            if self.cached.get(&b) == Some(&slot) {
                self.cached.remove(&b);
            }
            return;
        };
        if self.cached.get(&b) == Some(&slot) {
            let next = others.remove(0);
            self.cached.insert(b, next);
        } else if let Some(k) = others.iter().position(|&s| s == slot) {
            others.remove(k);
        }
        if others.is_empty() {
            self.copies.remove(&b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine(gpu_blocks: u64, cpu_blocks: u64) -> Engine {
        Engine::new(TierCapacity {
            gpu_blocks,
            cpu_blocks,
        })
    }

    /// A prompt of `blocks` full blocks plus `extra` tokens, identities `base..base + blocks`.
    fn req(base: u64, blocks: u64, extra: u64, out: u64) -> EngineRequest {
        EngineRequest {
            prompt: (base..base + blocks).collect(),
            prompt_tokens: blocks * 16 + extra,
            output_tokens: out,
        }
    }

    #[test]
    fn a_shared_prefix_is_a_hit_and_the_last_token_is_computed() {
        let mut e = engine(64, 0);
        let a = e.admit(1, req(100, 4, 5, 1)).unwrap();
        assert_eq!(
            a.sources,
            PromptSources {
                gpu: 0,
                cpu: 0,
                computed: 69
            }
        );
        e.finish(1);
        // Same 4 blocks plus 3 new ones.
        let b = e.admit(2, req(100, 7, 0, 1)).unwrap();
        assert_eq!((b.gpu_blocks, b.sources.computed), (4, 48));
        e.finish(2);
        // A block-aligned prompt that is fully cached still computes its last block.
        let c = e.admit(3, req(100, 7, 0, 1)).unwrap();
        assert_eq!((c.gpu_blocks, c.sources.computed), (6, 16));
    }

    #[test]
    fn freeing_evicts_the_end_of_a_prefix_first() {
        // 8 usable blocks.
        let mut e = engine(9, 0);
        e.admit(1, req(100, 6, 0, 1)).unwrap();
        e.finish(1);
        // A 4-block request reuses the 2 never-used blocks, then the cached tail 105 and 104.
        e.admit(2, req(200, 4, 0, 1)).unwrap();
        e.finish(2);
        assert_eq!(e.stats.gpu_evictions, 2);
        let again = e.admit(3, req(100, 6, 0, 1)).unwrap();
        assert_eq!(
            again.gpu_blocks, 4,
            "blocks 100..103 survived, 104 and 105 were evicted"
        );
    }

    #[test]
    fn a_request_that_does_not_fit_beside_the_pinned_blocks_is_handed_back() {
        let mut e = engine(9, 0);
        e.admit(1, req(100, 6, 0, 1)).unwrap();
        // 4 more blocks do not fit beside the 6 pinned ones, and nothing of the pool has changed.
        let second = req(200, 4, 0, 1);
        assert_eq!(e.admit(2, second.clone()), Err(second.clone()));
        assert_eq!((e.stats.admitted, e.stats.gpu_evictions), (1, 0));
        e.finish(1);
        assert!(e.admit(2, second).is_ok());
        assert_eq!(e.stats.peak_pinned_blocks, 6);
        // One that exceeds the whole pool never fits.
        assert!(!e.reject_oversized(&req(300, 8, 0, 1)));
        assert!(e.reject_oversized(&req(300, 8, 0, 2)));
        assert_eq!(e.stats.oversized, 1);
    }

    #[test]
    fn concurrent_requests_share_pinned_prefix_blocks() {
        let mut e = engine(9, 0);
        e.admit(1, req(100, 6, 0, 1)).unwrap();
        // The same prefix while the first request runs: a hit on its pinned blocks.
        let b = e.admit(2, req(100, 7, 0, 1)).unwrap();
        assert_eq!(b.gpu_blocks, 6);
        assert_eq!(e.stats.peak_pinned_blocks, 7);
    }

    #[test]
    fn evicted_blocks_are_restored_from_the_cpu_tier() {
        let mut e = engine(9, 64);
        e.admit(1, req(100, 6, 0, 1)).unwrap();
        e.finish(1);
        assert_eq!(
            e.stats.cpu_stored_blocks, 6,
            "write-through of every full block"
        );
        e.admit(2, req(200, 8, 0, 1)).unwrap();
        e.finish(2);
        // The GPU lost 100..105, the CPU tier still has them.
        let back = e.admit(3, req(100, 7, 0, 1)).unwrap();
        assert_eq!((back.gpu_blocks, back.cpu_blocks), (0, 6));
        assert_eq!(
            back.sources,
            PromptSources {
                gpu: 0,
                cpu: 96,
                computed: 16
            }
        );
        assert_eq!(e.stats.restored_blocks, 6);
        e.finish(3);
        // After a restore only the blocks past the restored prefix are offered: one new block.
        assert_eq!(e.stats.cpu_stored_blocks, 6 + 8 + 1);
    }

    #[test]
    fn a_recomputed_block_stays_cached_after_its_first_copy_is_evicted() {
        // 4 usable blocks.
        let mut e = engine(5, 0);
        e.admit(1, req(100, 2, 0, 1)).unwrap();
        e.finish(1);
        // Fully cached and block aligned: 101 is recomputed into a second copy.
        let again = e.admit(2, req(100, 2, 0, 1)).unwrap();
        assert_eq!(again.gpu_blocks, 1);
        e.finish(2);
        // A new prompt evicts the never-used block and then the first copy of 101.
        e.admit(3, req(200, 2, 0, 1)).unwrap();
        e.finish(3);
        assert_eq!(e.stats.gpu_evictions, 1);
        let back = e.admit(4, req(100, 2, 1, 1)).unwrap();
        assert_eq!(back.gpu_blocks, 2, "the second copy of 101 still hits");
    }

    #[test]
    fn a_hit_takes_the_copy_running_requests_pin() {
        // 5 usable blocks.
        let mut e = engine(6, 0);
        e.admit(1, req(100, 2, 0, 1)).unwrap();
        e.finish(1);
        // Running: 100 and a pinned second copy of 101; the first copy of 101 is free.
        e.admit(2, req(100, 2, 0, 1)).unwrap();
        let b = e.admit(3, req(100, 2, 1, 1)).unwrap();
        assert_eq!(b.gpu_blocks, 2);
        // Request 3 pins only its new partial block beside the two shared ones.
        assert_eq!(e.stats.peak_pinned_blocks, 3);
    }

    #[test]
    fn output_blocks_take_space_and_are_written_through() {
        let mut e = engine(64, 64);
        // 2 prompt blocks and 40 output tokens: 32 + 39 KV tokens = 4 full blocks and a partial one.
        e.admit(1, req(100, 2, 0, 40)).unwrap();
        assert_eq!(e.stats.peak_pinned_blocks, 5);
        e.finish(1);
        assert_eq!(e.stats.cpu_stored_blocks, 4);
        // Output blocks are never shared.
        let again = e.admit(2, req(100, 2, 0, 1)).unwrap();
        assert_eq!(again.gpu_blocks, 1);
    }

    #[test]
    fn a_gpu_only_engine_recomputes_what_it_evicted() {
        let mut e = engine(9, 0);
        e.admit(1, req(100, 6, 0, 1)).unwrap();
        e.finish(1);
        e.admit(2, req(200, 8, 0, 1)).unwrap();
        e.finish(2);
        let back = e.admit(3, req(100, 6, 0, 1)).unwrap();
        assert_eq!(
            (back.gpu_blocks, back.cpu_blocks, back.sources.computed),
            (0, 0, 96)
        );
    }
}
