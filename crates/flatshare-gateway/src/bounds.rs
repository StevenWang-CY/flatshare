//! What a request may make the engine generate: how many tokens its reply may take, and how many choices it may ask
//! for. The gateway reads both as the route's engine does, so that no body it forwards means more to the engine than
//! the gateway allowed.
//!
//! vLLM's request models ignore fields they do not know, and each route reads its own limit: Chat Completions
//! `max_completion_tokens`, or else its deprecated `max_tokens`; Completions and Messages `max_tokens`; the Responses
//! API `max_output_tokens`. A capped body therefore gets its route's own fields, at the lower of the client's limit and
//! the cap, and loses the others. A body that sets one of these fields twice is refused, because Python's parser keeps
//! the last of the two and this one would not; so is a value that is not null or a whole number, such as `"64"`, which
//! vLLM would read as a count.
//!
//! `n` is a request's choices, and with `use_beam_search` its beam's width; `best_of` is the same multiplier for the
//! engines that read it. `max_choices` bounds both.

use std::io::Write as _;

use http::StatusCode;
use serde_json::value::RawValue;

use crate::answer::Answer;
use crate::types::Route;

/// The fields read here: the reply limits, and the choices.
const FIELDS: [&str; 5] = [
    "max_completion_tokens",
    "max_tokens",
    "max_output_tokens",
    "n",
    "best_of",
];
const REPLY_LIMITS: usize = 3;

/// The reply limits that the engine of `route` reads, by their place in [`FIELDS`]: the first that is not null holds.
fn limits_of(route: Route) -> &'static [usize] {
    match route {
        Route::ChatCompletions => &[0, 1],
        Route::Completions | Route::Messages => &[1],
        Route::Responses => &[2],
        _ => &[],
    }
}

/// vLLM's limit for a Completions body without `max_tokens`; a null one is no limit.
const COMPLETIONS_DEFAULT: u64 = 16;

/// What a rewrite bounds: the reply of a request of `route`, at `cap` tokens if its class has a cap, and its choices.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bounds {
    pub route: Route,
    pub cap: Option<u32>,
    pub max_choices: u32,
}

/// The reply limits a body asks for: each absent, null (`Some(None)`) or a count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Asked([Option<Option<u64>>; REPLY_LIMITS]);

impl Asked {
    /// The limit as the engine of `route` reads it.
    fn limit(&self, route: Route) -> Option<u64> {
        let fields = limits_of(route);
        if route == Route::Completions && self.0[fields[0]].is_none() {
            return Some(COMPLETIONS_DEFAULT);
        }
        fields.iter().find_map(|&i| self.0[i].flatten())
    }

    /// The limit under a cap: the lower of the two.
    fn capped(&self, route: Route, cap: u32) -> u64 {
        let cap = u64::from(cap);
        self.limit(route).map_or(cap, |asked| asked.min(cap))
    }

    /// Writes the reply limits of `route` under `cap`, each followed by a comma. Chat Completions gets both of its own,
    /// so that the engine reads the same limit whichever it takes.
    pub fn write_capped(&self, json: &mut Vec<u8>, route: Route, cap: u32) {
        let limit = self.capped(route, cap);
        for &i in limits_of(route) {
            write!(json, "\"{}\":{limit},", FIELDS[i]).expect("writing to a Vec cannot fail");
        }
    }
}

/// Whether `key` is a reply limit, which a capped body gets anew.
pub(crate) fn is_reply_limit(key: &str) -> bool {
    FIELDS[..REPLY_LIMITS].contains(&key)
}

/// Reads and checks the reply limits and the choices among a body's members: each at most once, every limit null or a
/// count, every choice null or a count from 1 to `max_choices`.
pub(crate) fn read(members: &[(String, &RawValue)], max_choices: u32) -> Result<Asked, Answer> {
    let mut asked = Asked::default();
    let mut seen = [false; FIELDS.len()];
    for (key, value) in members {
        let Some(i) = FIELDS.iter().position(|field| field == key) else {
            continue;
        };
        let field = FIELDS[i];
        let invalid = |code, message| Answer {
            param: Some(field),
            ..Answer::new(StatusCode::BAD_REQUEST, code, message)
        };
        if std::mem::replace(&mut seen[i], true) {
            let message = format!("the request body sets {field} more than once");
            return Err(invalid("duplicate_field", message));
        }
        match count(value) {
            Some(limit) if i < REPLY_LIMITS => asked.0[i] = Some(limit),
            None if i < REPLY_LIMITS => {
                let most = u64::MAX;
                let message =
                    format!("{field} must be null or a whole number of tokens from 0 to {most}");
                return Err(invalid("invalid_reply_limit", message));
            }
            Some(Some(0)) | None => {
                let message = format!("{field} must be null or a whole number from 1");
                return Err(invalid("invalid_choices", message));
            }
            Some(Some(n)) if n > u64::from(max_choices) => {
                let message = format!(
                    "{field} is {n}, and this gateway serves at most {max_choices} (max_choices) a request"
                );
                return Err(invalid("too_many_choices", message));
            }
            Some(_) => {}
        }
    }
    Ok(asked)
}

/// A value that is null (`Some(None)`) or a whole number of 64 bits; `None` for anything else.
fn count(value: &RawValue) -> Option<Option<u64>> {
    if value.get() == "null" {
        return Some(None);
    }
    serde_json::from_str(value.get()).ok().map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::{cap_reply, rewrite};
    use crate::metrics::Metrics;
    use crate::util::assert_checked_in;

    fn asked(members: &[(&str, &str)], max_choices: u32) -> Result<Asked, Answer> {
        let members: Vec<(String, &RawValue)> = members
            .iter()
            .map(|(key, value)| ((*key).to_owned(), serde_json::from_str(value).unwrap()))
            .collect();
        read(&members, max_choices)
    }

    #[test]
    fn no_field_read_here_is_one_the_rewrite_removes() {
        let removed = flatshare_proto::headers::ENGINE_CONTROL_BODY_FIELDS;
        assert!(FIELDS.iter().all(|field| !removed.contains(field)));
    }

    #[test]
    fn each_route_reads_its_own_limit_as_vllm_does() {
        use Route::*;
        const COMPLETION: &str = "max_completion_tokens";
        const TOKENS: &str = "max_tokens";
        const OUTPUT: &str = "max_output_tokens";
        for (body, limits) in [
            (&[][..], [None, Some(16), None, None]),
            (&[(TOKENS, "40")], [Some(40), Some(40), None, Some(40)]),
            (&[(COMPLETION, "30")], [Some(30), Some(16), None, None]),
            (&[(OUTPUT, "20")], [None, Some(16), Some(20), None]),
            // Chat Completions reads max_completion_tokens first, whatever max_tokens says.
            (
                &[(TOKENS, "40"), (COMPLETION, "30")],
                [Some(30), Some(40), None, Some(40)],
            ),
            (
                &[(TOKENS, "40"), (COMPLETION, "null")],
                [Some(40), Some(40), None, Some(40)],
            ),
            // A null limit is no limit; on Completions, unlike an absent one.
            (&[(TOKENS, "null")], [None; 4]),
            (&[(TOKENS, "0")], [Some(0), Some(0), None, Some(0)]),
        ] {
            let asked = asked(body, 1).unwrap();
            let read = [ChatCompletions, Completions, Responses, Messages].map(|r| asked.limit(r));
            assert_eq!(read, limits, "{body:?}");
        }
    }

    #[test]
    fn limits_and_choices_that_the_engine_might_read_otherwise_are_refused() {
        for (body, code) in [
            (
                &[("max_tokens", "1"), ("max_tokens", "9000")][..],
                "duplicate_field",
            ),
            (&[("n", "1"), ("n", "8")], "duplicate_field"),
            (&[("max_tokens", "\"64\"")], "invalid_reply_limit"),
            (&[("max_completion_tokens", "64.0")], "invalid_reply_limit"),
            (&[("max_tokens", "1e3")], "invalid_reply_limit"),
            (&[("max_tokens", "-1")], "invalid_reply_limit"),
            (&[("max_tokens", "true")], "invalid_reply_limit"),
            (
                &[("max_tokens", "18446744073709551616")],
                "invalid_reply_limit",
            ),
            (&[("max_output_tokens", "[1]")], "invalid_reply_limit"),
            (&[("n", "0")], "invalid_choices"),
            (&[("n", "\"2\"")], "invalid_choices"),
            (&[("best_of", "-1")], "invalid_choices"),
            (&[("n", "8")], "too_many_choices"),
            (&[("best_of", "2")], "too_many_choices"),
        ] {
            let refused = asked(body, 1).unwrap_err();
            assert_eq!(
                (refused.status, refused.code, refused.param),
                (StatusCode::BAD_REQUEST, code, Some(body[0].0)),
                "{body:?}"
            );
        }
        assert_eq!(
            asked(&[("n", "5")], 4).unwrap_err().code,
            "too_many_choices"
        );
        // Nulls, and counts up to max_choices, are allowed; other fields are not read.
        for body in [
            &[("n", "4"), ("best_of", "null")][..],
            &[("n", "null"), ("temperature", "0.5")],
            &[("max_tokens", "18446744073709551615")],
        ] {
            assert!(asked(body, 4).is_ok(), "{body:?}");
        }
    }

    /// One case of `tests/fixtures/reply-caps.json`: a body of `route` under a class's `cap` and degrade's, and what
    /// the gateway made of it: the body it sends upstream with the reply limit it wrote, or its 400.
    #[derive(serde::Serialize)]
    struct Case {
        route: &'static str,
        cap: Option<u32>,
        degrade: Option<u32>,
        max_choices: u32,
        input: String,
        status: u16,
        #[serde(skip_serializing_if = "Option::is_none")]
        output: Option<String>,
        /// The reply limit the gateway wrote; none for a body it left as it was.
        #[serde(skip_serializing_if = "Option::is_none")]
        limit: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        code: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        param: Option<&'static str>,
    }

    /// The reply limits of the fixture's bodies: every field absent, null, under the cap and over it, alone and with
    /// the others in either order.
    const LIMITS: [&str; 19] = [
        "",
        r#","max_tokens":4000"#,
        r#","max_tokens":8"#,
        r#","max_tokens":null"#,
        r#","max_completion_tokens":4000"#,
        r#","max_completion_tokens":8"#,
        r#","max_completion_tokens":null"#,
        r#","max_output_tokens":4000"#,
        r#","max_output_tokens":8"#,
        r#","max_output_tokens":null"#,
        r#","max_completion_tokens":8,"max_tokens":4000"#,
        r#","max_completion_tokens":4000,"max_tokens":8"#,
        r#","max_completion_tokens":null,"max_tokens":8"#,
        r#","max_completion_tokens":null,"max_tokens":4000"#,
        r#","max_tokens":null,"max_completion_tokens":8"#,
        r#","max_output_tokens":8,"max_tokens":4000"#,
        r#","max_output_tokens":4000,"max_completion_tokens":8"#,
        r#","max_output_tokens":8,"max_completion_tokens":4000,"max_tokens":4000"#,
        r#","max_completion_tokens":null,"max_tokens":null,"max_output_tokens":null"#,
    ];

    /// Reply limits the gateway refuses: each field twice, the second time over the cap, and values that are not
    /// counts.
    const REFUSED: [&str; 9] = [
        r#","max_tokens":8,"max_tokens":4000"#,
        r#","max_completion_tokens":8,"max_completion_tokens":4000"#,
        r#","max_output_tokens":8,"max_output_tokens":4000"#,
        r#","max_tokens":"4000""#,
        r#","max_completion_tokens":4000.0"#,
        r#","max_output_tokens":4e3"#,
        r#","max_tokens":-1"#,
        r#","max_tokens":18446744073709551616"#,
        r#","max_tokens":[8]"#,
    ];

    /// Choices, with the max_choices of the gateway they are sent to.
    const ASKED_CHOICES: [(&str, u32); 10] = [
        (r#","n":1"#, 1),
        (r#","n":null"#, 1),
        (r#","n":2"#, 1),
        (r#","n":2"#, 2),
        (r#","n":4,"use_beam_search":true"#, 4),
        (r#","n":5,"use_beam_search":true"#, 4),
        (r#","n":0"#, 1),
        (r#","best_of":2"#, 1),
        (r#","n":1,"n":8"#, 1),
        (r#","n":3,"best_of":3"#, 4),
    ];

    /// Every case of the fixture, through the gateway's own rewrite: each route with each arrangement of limits under
    /// a class's cap or none and with degrade's or none, the refused limits under a cap, and the choices.
    fn reply_cap_cases() -> Vec<Case> {
        let metrics = Metrics::unregistered();
        let routes = [
            (
                Route::ChatCompletions,
                r#""model":"qwen","messages":[{"role":"user","content":"hi"}]"#,
            ),
            (Route::Completions, r#""model":"qwen","prompt":"hi""#),
            (Route::Responses, r#""model":"qwen","input":"hi""#),
            (
                Route::Messages,
                r#""model":"qwen","messages":[{"role":"user","content":"hi"}]"#,
            ),
        ];
        let mut inputs = Vec::new();
        for (route, content) in routes {
            for limits in LIMITS {
                for (cap, degrade) in [
                    (Some(24), None),
                    (None, None),
                    (Some(24), Some(16)),
                    (None, Some(16)),
                ] {
                    inputs.push((route, format!("{{{content}{limits}}}"), cap, degrade, 1));
                }
            }
            for limits in REFUSED {
                inputs.push((route, format!("{{{content}{limits}}}"), Some(24), None, 1));
            }
            for (choices, max_choices) in ASKED_CHOICES {
                inputs.push((
                    route,
                    format!("{{{content}{choices}}}"),
                    Some(24),
                    None,
                    max_choices,
                ));
            }
        }
        inputs
            .into_iter()
            .map(|(route, input, cap, degrade, max_choices)| {
                let bounds = Bounds {
                    route,
                    cap,
                    max_choices,
                };
                let case = |status| Case {
                    route: route.as_str(),
                    cap,
                    degrade,
                    max_choices,
                    input: input.clone(),
                    status,
                    output: None,
                    limit: None,
                    code: None,
                    param: None,
                };
                match rewrite(input.as_bytes(), "salt", None, bounds, &metrics) {
                    Ok(body) => {
                        let json = match degrade {
                            Some(degrade) => cap_reply(&body.json, bounds, degrade),
                            None => body.json,
                        };
                        let cap = cap.into_iter().chain(degrade).min();
                        let written: serde_json::Value = serde_json::from_slice(&json).unwrap();
                        let limit = |_| written[FIELDS[limits_of(route)[0]]].as_u64().unwrap();
                        Case {
                            output: Some(String::from_utf8(json.to_vec()).unwrap()),
                            limit: cap.map(limit),
                            ..case(200)
                        }
                    }
                    Err(refused) => Case {
                        code: Some(refused.code),
                        param: refused.param,
                        ..case(refused.status.as_u16())
                    },
                }
            })
            .collect()
    }

    /// The file that `python/flatshare_vllm/tests/test_gateway_caps.py` parses with vLLM's own request models.
    #[test]
    fn the_reply_caps_fixture_is_current() {
        let cases: Vec<String> = reply_cap_cases()
            .iter()
            .map(|case| serde_json::to_string(case).unwrap())
            .collect();
        let about = "The gateway's rewrite of reply limits and choices (src/bounds.rs), case by case: a body of a \
                     route, under a class's cap and degrade's (null: none) and max_choices, and the body the gateway \
                     sends upstream with the limit it wrote (status 200), or its 400. Written by `make \
                     gateway-fixtures`, checked by the gateway's tests, and read by \
                     python/flatshare_vllm/tests/test_gateway_caps.py, which parses each body with vLLM 0.32.0's own \
                     request models.";
        let fixture = format!(
            "{{\n  \"about\": {},\n  \"cases\": [\n    {}\n  ]\n}}\n",
            serde_json::to_string(about).unwrap(),
            cases.join(",\n    ")
        );
        assert_checked_in(
            "tests/fixtures/reply-caps.json",
            &fixture,
            "FLATSHARE_GATEWAY_WRITE_FIXTURES",
            "gateway-fixtures",
        );
    }
}
