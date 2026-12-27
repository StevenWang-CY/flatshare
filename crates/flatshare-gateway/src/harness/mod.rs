//! The evaluation's harness: an admission point in front of an unchanged engine, with the policies the evaluation
//! compared ([`flatshare_core::admission`]), their configuration (`[admission]`) and their metric families.
//!
//! A deployment runs none of it: the room for a call is made in the engine (`docs/DECISIONS.md`). Without an
//! `[admission]` policy the gateway has no admission point. With one, a request reaches the harness only through its
//! wait ([`Admission::admit`]) and its [`Ticket`], and the lifecycle events through [`Admission::events`].

mod admission;
pub(crate) mod config;
mod metrics;
mod realtime;

pub(crate) use admission::{Admission, Ticket};
#[cfg(test)]
pub(crate) use metrics::register_every_family;
