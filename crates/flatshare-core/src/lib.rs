//! What the gateway and the simulator share: pure code without I/O or a clock. Callers pass token counts and events, and
//! get durations and decisions back.
//!
//! - [`step`]: how long one engine step takes, from what it carries;
//! - [`geometry`]: the size of a KV block, and how many each tier holds;
//! - [`admission`]: the policies that the evaluation runs in the gateway, in front of an unchanged engine: whether a
//!   request goes upstream now, waits or is refused.

pub mod admission;
pub mod geometry;
pub mod step;

pub use geometry::{KvGeometry, RTX_5060_TI_CPU_BYTES, RTX_5060_TI_POOL_TOKENS, TierCapacity};
pub use step::{Linear, StepCost, StepLoad};
