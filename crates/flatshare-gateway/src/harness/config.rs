//! `[admission]`: the admission policy and the bounds of its queues. An empty table, or policy "none", configures no
//! admission point. Each policy takes its own keys, and one that it does not read is refused, so that no setting
//! silently does nothing.

use std::num::{NonZeroU32, NonZeroU64};
use std::time::Duration;

use flatshare_core::RTX_5060_TI_POOL_TOKENS;
use flatshare_core::admission::{Ceilings, Lifecycle, Policy, Throttle, Trigger};
use serde::de::DeserializeOwned;

use crate::config::Seconds;

/// The admission policy, and how many requests may wait for how long.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionConfig {
    pub policy: Policy,
    /// The requests each class's queue may hold; one that would wait beyond them gets 429.
    pub queue_limit: usize,
    /// How long a request may wait: `queue_timeout_s`, after which it gets 503, or under the lifecycle policy
    /// `max_defer_s`, after which it is admitted regardless.
    pub max_wait: Duration,
    /// How long a realtime session stays in a state of its turn that no event moves it on from. Only the lifecycle
    /// policy follows the turns.
    pub state_timeout: Duration,
}

/// The keys of the table that nothing has read yet.
struct Keys(toml::Table);

impl Keys {
    fn take<T: DeserializeOwned>(&mut self, key: &str) -> Result<Option<T>, String> {
        self.0
            .remove(key)
            .map(|value| value.try_into())
            .transpose()
            .map_err(|err: toml::de::Error| format!("admission.{key}: {}", err.message()))
    }

    fn needed<T: DeserializeOwned>(&mut self, key: &str) -> Result<T, String> {
        self.take(key)?
            .ok_or_else(|| format!("admission.{key} is missing"))
    }
}

/// The admission point that the table configures, if any.
pub(crate) fn validate(table: toml::Table) -> Result<Option<AdmissionConfig>, String> {
    if table.is_empty() {
        return Ok(None);
    }
    let mut keys = Keys(table);
    let name: String = keys.needed("policy")?;
    let policy = match &*name {
        "none" => None,
        "static-cap" => {
            let cap: NonZeroU32 = keys.needed("background_max_in_flight")?;
            Some(Policy::StaticCap {
                background_max_in_flight: cap.get(),
            })
        }
        "token-reservation" => Some(token_reservation(&mut keys)?),
        "flow-control" => Some(flow_control(&mut keys)?),
        "preempt-resubmit" => Some(Policy::PreemptResubmit),
        "lifecycle" => Some(Policy::Lifecycle(lifecycle(&mut keys)?)),
        _ => {
            return Err(format!(
                "admission.policy {name:?}: expected none, static-cap, token-reservation, flow-control, \
                 preempt-resubmit or lifecycle"
            ));
        }
    };
    let config = policy.map(|policy| bounds(policy, &mut keys)).transpose()?;
    match keys.0.keys().next() {
        Some(key) => Err(format!(
            "admission.{key} does not apply: policy {name} does not read it, or only for a mechanism that is \
             switched off"
        )),
        None => Ok(config),
    }
}

/// The bounds of `policy`'s queues.
fn bounds(policy: Policy, keys: &mut Keys) -> Result<AdmissionConfig, String> {
    // A minute ends a wait well before clients give up on their own.
    let (mut wait, mut wait_s, mut holds) = ("queue_timeout_s", 60, true);
    // Longer than any state of a turn in the evaluation, so that only a lost event ends one by timeout.
    let mut state_timeout = Duration::from_secs(10);
    if let Policy::Lifecycle(on) = policy {
        // Longer than a turn is armed there (about 4 s), so that aging admits only what a stuck arming holds back.
        (wait, wait_s) = ("max_defer_s", 10);
        holds = on.headroom.is_some() || on.throttle.is_some();
        if let Some(Seconds(set)) = keys.take("state_timeout_s")? {
            state_timeout = set;
        }
    }
    // A policy that holds nothing back queues nothing.
    let (queue_limit, max_wait) = if holds {
        (keys.take("queue_limit")?, keys.take(wait)?)
    } else {
        (None, None)
    };
    Ok(AdmissionConfig {
        policy,
        queue_limit: queue_limit.unwrap_or(1024),
        max_wait: max_wait.map_or(Duration::from_secs(wait_s), |Seconds(set)| set),
        state_timeout,
    })
}

fn token_reservation(keys: &mut Keys) -> Result<Policy, String> {
    let pool_tokens = keys.take("pool_tokens")?.unwrap_or(RTX_5060_TI_POOL_TOKENS);
    let reserved_tokens = keys.needed("reserved_tokens")?;
    if reserved_tokens >= pool_tokens {
        return Err(format!(
            "admission.reserved_tokens ({reserved_tokens}) must be less than pool_tokens ({pool_tokens})"
        ));
    }
    Ok(Policy::TokenReservation {
        pool_tokens,
        reserved_tokens,
    })
}

fn flow_control(keys: &mut Keys) -> Result<Policy, String> {
    let ceilings: Ceilings = keys.needed("ceilings")?;
    if ceilings.background == 0 {
        return Err("admission.ceilings must be positive".into());
    }
    if ceilings.realtime < ceilings.interactive || ceilings.interactive < ceilings.background {
        return Err(
            "admission.ceilings must not increase from realtime to background: the lower classes are held back first"
                .into(),
        );
    }
    Ok(Policy::FlowControl { ceilings })
}

/// The lifecycle policy's three mechanisms, on unless switched off. Only a mechanism that is on reads its keys.
fn lifecycle(keys: &mut Keys) -> Result<Lifecycle, String> {
    let mut on = |key| Ok::<bool, String>(keys.take(key)?.unwrap_or(true));
    let (headroom, throttle, degrade) = (on("headroom")?, on("throttle")?, on("degrade")?);
    let mut policy = Lifecycle {
        pool_tokens: RTX_5060_TI_POOL_TOKENS,
        headroom_tokens: 0,
        headroom: None,
        throttle: None,
        degrade_max_tokens: None,
    };
    if headroom || degrade {
        if let Some(pool) = keys.take("pool_tokens")? {
            policy.pool_tokens = pool;
        }
        policy.headroom_tokens = keys.needed("headroom_tokens")?;
        if !(1..policy.pool_tokens).contains(&policy.headroom_tokens) {
            return Err(format!(
                "admission.headroom_tokens ({}) must be positive and less than pool_tokens ({})",
                policy.headroom_tokens, policy.pool_tokens
            ));
        }
    }
    if headroom {
        policy.headroom = Some(keys.take("trigger")?.unwrap_or(Trigger::Onset));
    }
    if throttle {
        let ms: f64 = keys.needed("critical_prefill_budget_ms")?;
        let budget = Duration::try_from_secs_f64(ms / 1e3).map_err(
            |_| "admission.critical_prefill_budget_ms must be a number of milliseconds, 0 or more",
        )?;
        // The RTX 5060 Ti's `--max-num-batched-tokens`.
        let step_tokens = keys
            .take("max_num_batched_tokens")?
            .map_or(512, NonZeroU64::get);
        policy.throttle = Some(Throttle {
            budget,
            step_tokens,
        });
    }
    if degrade {
        let cap: NonZeroU32 = keys.needed("degrade_max_tokens")?;
        policy.degrade_max_tokens = Some(cap.get());
    }
    Ok(policy)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `[admission]` from its keys, as the configuration file holds them.
    fn parse(keys: &str) -> Result<Option<AdmissionConfig>, String> {
        validate(toml::from_str(keys).unwrap())
    }

    fn lifecycle(keys: &str) -> Result<AdmissionConfig, String> {
        parse(&format!("policy = \"lifecycle\"\n{keys}")).map(Option::unwrap)
    }

    #[test]
    fn each_policy_takes_its_own_keys_and_defaults() {
        for none in ["", "policy = \"none\""] {
            assert_eq!(parse(none), Ok(None));
        }
        let defaults = |policy| AdmissionConfig {
            policy,
            queue_limit: 1024,
            max_wait: Duration::from_secs(60),
            state_timeout: Duration::from_secs(10),
        };
        let ceilings = Ceilings {
            realtime: 16,
            interactive: 12,
            background: 8,
        };
        for (keys, config) in [
            (
                "policy = \"static-cap\"\nbackground_max_in_flight = 4",
                defaults(Policy::StaticCap {
                    background_max_in_flight: 4,
                }),
            ),
            (
                "policy = \"token-reservation\"\nreserved_tokens = 2048\nqueue_limit = 8\nqueue_timeout_s = 290",
                AdmissionConfig {
                    queue_limit: 8,
                    max_wait: Duration::from_secs(290),
                    ..defaults(Policy::TokenReservation {
                        pool_tokens: RTX_5060_TI_POOL_TOKENS,
                        reserved_tokens: 2048,
                    })
                },
            ),
            (
                "policy = \"flow-control\"\nceilings = { realtime = 16, interactive = 12, background = 8 }",
                defaults(Policy::FlowControl { ceilings }),
            ),
            (
                "policy = \"preempt-resubmit\"",
                defaults(Policy::PreemptResubmit),
            ),
        ] {
            assert_eq!(parse(keys), Ok(Some(config)), "{keys}");
        }
    }

    #[test]
    fn a_policys_table_with_a_wrong_missing_or_foreign_key_is_refused() {
        let cap = "policy = \"static-cap\"\nbackground_max_in_flight = 2";
        for (keys, cause) in [
            ("polcy = \"none\"", "policy is missing"),
            ("queue_limit = 4", "policy is missing"),
            ("policy = \"static_cap\"", "expected none, static-cap"),
            (
                "policy = \"none\"\nqueue_limit = 4",
                "queue_limit does not apply",
            ),
            (
                "policy = \"static-cap\"",
                "background_max_in_flight is missing",
            ),
            (
                "policy = \"static-cap\"\nbackground_max_in_flight = 0",
                "background_max_in_flight: invalid value",
            ),
            (
                &format!("{cap}\nreserved_tokens = 1"),
                "reserved_tokens does not apply",
            ),
            (
                &format!("{cap}\nmax_defer_s = 1"),
                "max_defer_s does not apply",
            ),
            (
                &format!("{cap}\nqueue_timeout_s = 0"),
                "queue_timeout_s: 0.0 is not a positive",
            ),
            (
                "policy = \"token-reservation\"",
                "reserved_tokens is missing",
            ),
            (
                "policy = \"token-reservation\"\nreserved_tokens = 40000",
                "must be less than pool_tokens (36400)",
            ),
            ("policy = \"flow-control\"", "ceilings is missing"),
            (
                "policy = \"flow-control\"\nceilings = { realtime = 8, background = 4 }",
                "ceilings: missing field `interactive`",
            ),
            (
                "policy = \"flow-control\"\nceilings = { realtime = 4, interactive = 8, background = 4 }",
                "must not increase",
            ),
            (
                "policy = \"flow-control\"\nceilings = { realtime = 4, interactive = 4, background = 0 }",
                "must be positive",
            ),
            (
                "policy = \"preempt-resubmit\"\nbackground_max_in_flight = 4",
                "background_max_in_flight does not apply",
            ),
        ] {
            let err = parse(keys).unwrap_err();
            assert!(
                err.starts_with("admission") && err.contains(cause),
                "{keys}: {err}"
            );
        }
    }

    const HEADROOM: &str = "headroom_tokens = 1024\n";
    const THROTTLE: &str = "critical_prefill_budget_ms = 250\n";
    const DEGRADE: &str = "degrade_max_tokens = 24\n";

    #[test]
    fn the_lifecycle_policy_switches_each_mechanism_with_its_own_keys() {
        let throttle = Throttle {
            budget: Duration::from_millis(250),
            step_tokens: 512,
        };
        let full = Lifecycle {
            pool_tokens: RTX_5060_TI_POOL_TOKENS,
            headroom_tokens: 1024,
            headroom: Some(Trigger::Onset),
            throttle: Some(throttle),
            degrade_max_tokens: Some(24),
        };
        let all = format!("{HEADROOM}{THROTTLE}{DEGRADE}");
        assert_eq!(
            lifecycle(&all),
            Ok(AdmissionConfig {
                policy: Policy::Lifecycle(full),
                queue_limit: 1024,
                max_wait: Duration::from_secs(10),
                state_timeout: Duration::from_secs(10),
            })
        );
        assert_eq!(
            lifecycle(&format!(
                "{all}trigger = \"request\"\npool_tokens = 20000\nmax_defer_s = 4.5\nstate_timeout_s = 30\n\
                 queue_limit = 16\nmax_num_batched_tokens = 1024"
            )),
            Ok(AdmissionConfig {
                policy: Policy::Lifecycle(Lifecycle {
                    pool_tokens: 20_000,
                    headroom: Some(Trigger::Request),
                    throttle: Some(Throttle {
                        step_tokens: 1024,
                        ..throttle
                    }),
                    ..full
                }),
                queue_limit: 16,
                max_wait: Duration::from_secs_f64(4.5),
                state_timeout: Duration::from_secs(30),
            })
        );
        for (keys, policy) in [
            (
                format!("throttle = false\n{HEADROOM}{DEGRADE}"),
                Lifecycle {
                    throttle: None,
                    ..full
                },
            ),
            (
                format!("headroom = false\n{all}"),
                Lifecycle {
                    headroom: None,
                    ..full
                },
            ),
            (
                format!("degrade = false\n{HEADROOM}{THROTTLE}"),
                Lifecycle {
                    degrade_max_tokens: None,
                    ..full
                },
            ),
            (
                "headroom = false\ndegrade = false\ncritical_prefill_budget_ms = 0".to_owned(),
                Lifecycle {
                    headroom_tokens: 0,
                    headroom: None,
                    throttle: Some(Throttle {
                        budget: Duration::ZERO,
                        ..throttle
                    }),
                    degrade_max_tokens: None,
                    ..full
                },
            ),
        ] {
            let config = lifecycle(&keys).unwrap();
            assert_eq!(config.policy, Policy::Lifecycle(policy), "{keys}");
        }
    }

    #[test]
    fn a_lifecycle_key_applies_only_while_a_mechanism_that_reads_it_is_on() {
        let all = format!("{HEADROOM}{THROTTLE}{DEGRADE}");
        let throttle_alone = format!("headroom = false\ndegrade = false\n{THROTTLE}");
        let degrade_alone = format!("headroom = false\nthrottle = false\n{HEADROOM}{DEGRADE}");
        // Each key is read while one mechanism that reads it is on, and the sessions are followed with every one off.
        for keys in [
            format!("{degrade_alone}pool_tokens = 2000"),
            format!("{throttle_alone}max_defer_s = 5\nqueue_limit = 16"),
            "headroom = false\nthrottle = false\ndegrade = false\nstate_timeout_s = 30".to_owned(),
        ] {
            assert!(lifecycle(&keys).is_ok(), "{keys}");
        }
        for (keys, cause) in [
            (String::new(), "headroom_tokens is missing"),
            (
                format!("{HEADROOM}{DEGRADE}"),
                "critical_prefill_budget_ms is missing",
            ),
            (
                format!("{HEADROOM}{THROTTLE}"),
                "degrade_max_tokens is missing",
            ),
            (
                format!("{all}throttle = false"),
                "critical_prefill_budget_ms does not apply",
            ),
            (
                format!("{HEADROOM}{DEGRADE}throttle = false\nmax_num_batched_tokens = 512"),
                "max_num_batched_tokens does not apply",
            ),
            (
                format!("{all}degrade = false"),
                "degrade_max_tokens does not apply",
            ),
            (
                format!("{all}headroom = false\ntrigger = \"onset\""),
                "trigger does not apply",
            ),
            (
                format!("{throttle_alone}{HEADROOM}"),
                "headroom_tokens does not apply",
            ),
            (
                format!("{throttle_alone}pool_tokens = 1000"),
                "pool_tokens does not apply",
            ),
            (
                format!("{degrade_alone}max_defer_s = 5"),
                "max_defer_s does not apply",
            ),
            (
                format!("{degrade_alone}queue_limit = 16"),
                "queue_limit does not apply",
            ),
            (
                format!("{all}queue_timeout_s = 60"),
                "queue_timeout_s does not apply",
            ),
            (
                format!("{all}max_num_batched_tokens = 0"),
                "max_num_batched_tokens: invalid value",
            ),
            (
                format!("headroom_tokens = 36400\n{THROTTLE}{DEGRADE}"),
                "must be positive and less than pool_tokens (36400)",
            ),
            (
                format!("{HEADROOM}{DEGRADE}critical_prefill_budget_ms = -1"),
                "a number of milliseconds, 0 or more",
            ),
            (
                format!("{HEADROOM}{THROTTLE}degrade_max_tokens = 0"),
                "degrade_max_tokens: invalid value",
            ),
            (
                format!("{all}max_defer_s = 0"),
                "max_defer_s: 0.0 is not a positive",
            ),
            (
                format!("{all}trigger = \"speech\""),
                "trigger: unknown variant `speech`",
            ),
        ] {
            let err = lifecycle(&keys).unwrap_err();
            assert!(err.contains(cause), "{keys}: {err}");
        }
    }
}
