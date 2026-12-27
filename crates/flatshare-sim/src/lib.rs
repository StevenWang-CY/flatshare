//! `flatshare-sim`: a trace-driven simulator of vLLM's KV cache and step loop under coding-agent sessions.
//!
//! It replays recorded Claude Code sessions as AIPerf's `agentic_replay` sends them ([`aiperf`], [`replay`]) through a
//! model of vLLM 0.32: the GPU prefix cache with the OffloadingConnector's CPU tier behind it ([`engine`]), and the step
//! loop with its waiting queue ([`scheduler`]), whose steps take the times `flatshare-core`'s fitted model gives them.
//! [`metrics`] summarizes a run, [`queue`] compares the orders of the waiting queue, and [`replay_log`] drives the model
//! with a measured AIPerf run.

pub mod aiperf;
pub mod corpus;
pub mod engine;
pub mod metrics;
pub mod prefix;
pub mod queue;
pub mod replay;
pub mod replay_log;
pub mod scheduler;
pub mod trace;
