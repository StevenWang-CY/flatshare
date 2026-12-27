//! The gateway's own error answers, in the OpenAI format. What refuses a request says why in its own module, as an
//! [`Answer`], and the request's record sends it ([`crate::exchange::Exchange::answer`]).

use http::StatusCode;

use crate::types::Outcome;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Answer {
    pub status: StatusCode,
    /// What failed; the error's `type` is only the OpenAI class of the status.
    pub code: &'static str,
    pub message: String,
    /// The field of the body at fault.
    pub param: Option<&'static str>,
    /// Whether to send `Retry-After: 1`: the gateway did not take the request, and may take it when it is sent again.
    pub retry: bool,
    /// How the request ended.
    pub outcome: Outcome,
}

impl Answer {
    /// An error for which the client is at fault with a 4xx `status`, and the upstream with another.
    pub fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
            param: None,
            retry: false,
            outcome: if status.is_client_error() {
                Outcome::Invalid
            } else {
                Outcome::TransportError
            },
        }
    }

    /// A 503 for a request that the gateway cannot take now.
    pub fn unavailable(code: &'static str, outcome: Outcome, message: impl Into<String>) -> Self {
        Self {
            retry: true,
            outcome,
            ..Self::new(StatusCode::SERVICE_UNAVAILABLE, code, message)
        }
    }

    /// The error's `type`.
    pub fn kind(&self) -> &'static str {
        match self.status {
            StatusCode::UNAUTHORIZED => "authentication_error",
            StatusCode::FORBIDDEN => "permission_error",
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            status if status.is_server_error() => "server_error",
            _ => "invalid_request_error",
        }
    }
}
