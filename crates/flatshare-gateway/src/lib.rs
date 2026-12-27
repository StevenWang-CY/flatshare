//! `flatshare-gateway`: the front door of one vLLM engine, or of several GPU nodes. The README says what it does and
//! why; this is the way of a request through the modules:
//!
//! 1. [`routes`] picks a handler, and [`proxy`] takes an inference request through the steps below;
//! 2. [`auth`] finds its tenant, and [`sanitize`] strips its headers and resolves its class and session;
//! 3. [`intake`] bounds the requests in flight, and [`body`] reads the body and rewrites it for the engine, with the
//!    reply limits of [`bounds`];
//! 4. [`nodes`] places it on a GPU node, or it goes to the one [`engine`] ([`upstream`] is its connection pool,
//!    [`canary`] its state as inference finds it);
//! 5. [`relay`] streams the response, within the request's [`deadline`]s, and reads its [`usage`];
//! 6. its [`exchange`] writes its [`metrics`] and its log line, however it ended.
//!
//! [`server`] binds the listeners and drains them. A reload hands them to a successor ([`handover`], [`systemd`]),
//! which counts what its predecessor still holds ([`ledger`]). [`harness`] holds the evaluation's admission policies,
//! which only an `[admission]` table runs.

mod answer;
mod auth;
mod body;
mod bounds;
mod canary;
pub mod config;
mod deadline;
mod drain;
mod engine;
mod events;
mod exchange;
pub mod handover;
mod harness;
mod intake;
mod ledger;
mod metrics;
mod nodes;
mod proxy;
mod relay;
mod routes;
mod sanitize;
mod server;
mod sessions;
mod state;
pub mod systemd;
mod types;
mod upstream;
mod usage;
mod util;

pub use config::{Config, ConfigError, ListenAddr};
pub use ledger::{Followed, Ledger};
pub use server::{MetricsReader, Server};
pub use systemd::Inherited;
