//! The request path's vocabulary: the API routes, how a request ended, why an upstream request or an event stream
//! failed, and the engine's state. Each value is a label of the metrics and a field of the log lines.

use crate::deadline::Timeout;

/// An enum whose values are labels: `LABELS` holds them in order, and `as_str` is a value's own.
macro_rules! labels {
    ($(#[$meta:meta])* $vis:vis enum $name:ident {
        $($(#[$doc:meta])* $variant:ident = $label:literal,)+
    }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        $vis enum $name {
            $($(#[$doc])* $variant,)+
        }

        impl $name {
            $vis const LABELS: [&'static str; [$($label),+].len()] = [$($label),+];

            #[allow(dead_code, reason = "some are only counted, by their place in LABELS")]
            $vis const fn as_str(self) -> &'static str {
                Self::LABELS[self as usize]
            }
        }
    };
}
pub(crate) use labels;

labels! {
    /// The API routes.
    pub(crate) enum Route {
        ChatCompletions = "/v1/chat/completions",
        Completions = "/v1/completions",
        Responses = "/v1/responses",
        /// The Anthropic Messages API, as Claude Code sends it.
        Messages = "/v1/messages",
        /// A Messages body's prompt tokens, generating nothing.
        CountTokens = "/v1/messages/count_tokens",
        Models = "/v1/models",
        Events = "/v1/events",
        Sessions = "/v1/sessions",
        Session = "/v1/sessions/{id}",
        /// Any path or method the gateway does not serve.
        Other = "other",
    }
}

impl Route {
    /// How many of the routes, the first ones, are inference routes: they proxy a request body, and their requests
    /// are offered, admitted and ended.
    pub const INFERENCE: usize = 5;

    pub const fn is_inference(self) -> bool {
        (self as usize) < Self::INFERENCE
    }
}

labels! {
    /// How an inference request ended: its terminal event, one a request.
    pub(crate) enum Outcome {
        /// A 2xx response relayed to its end.
        Completed = "completed",
        /// The engine answered 4xx (the request's own fault, such as a prompt over the context), relayed to its end.
        UpstreamClientError = "upstream_client_error",
        /// The engine answered another status than 2xx or 4xx, relayed to its end.
        UpstreamServerError = "upstream_server_error",
        /// The upstream failed: no connection, one that closed before the response headers, or a body that broke off.
        TransportError = "transport_error",
        /// The client went away first; the gateway closed the upstream request.
        Cancelled = "cancelled",
        /// The client stopped reading for longer than the stall timeout; the gateway aborted both sides.
        Stalled = "stalled",
        /// The admission policy shed it to make room for a stricter class.
        Shed = "shed",
        /// A stop or a reload ended it: a background request at the drain's cut, any request at the drain's timeout,
        /// or one that had not gone upstream when the gateway handed its sockets over.
        Drained = "drained",
        /// One of its deadlines passed ([`crate::deadline`]).
        TimeoutUpload = "timeout_upload",
        TimeoutQueue = "timeout_queue",
        TimeoutHeaders = "timeout_headers",
        TimeoutFirstContent = "timeout_first_content",
        TimeoutIdle = "timeout_idle",
        TimeoutTotal = "timeout_total",
        /// The intake refused it ([`crate::intake`]): the gateway, its class or its tenant had its requests in
        /// flight, or the budget for bodies was full.
        RefusedInFlight = "refused_in_flight",
        RefusedClass = "refused_class",
        RefusedTenant = "refused_tenant",
        RefusedBodyBytes = "refused_body_bytes",
        /// The admission point's queues were full.
        RefusedQueue = "refused_queue",
        /// The engine was not ready, or no node could take the request; its 503 says which.
        NotReady = "not_ready",
        /// The gateway refused it as malformed or unauthorized: 400, 401, 404, 405 or 413.
        Invalid = "invalid",
    }
}

impl Outcome {
    /// The outcome of a request whose `timeout` passed.
    pub const fn timeout(timeout: Timeout) -> Self {
        match timeout {
            Timeout::Upload => Self::TimeoutUpload,
            Timeout::Queue => Self::TimeoutQueue,
            Timeout::Headers => Self::TimeoutHeaders,
            Timeout::FirstContent => Self::TimeoutFirstContent,
            Timeout::Idle => Self::TimeoutIdle,
            Timeout::Total => Self::TimeoutTotal,
        }
    }

    /// Whether a response that had begun with a good status went wrong, which its log line warns of.
    pub const fn failed(self) -> bool {
        matches!(
            self,
            Self::TransportError
                | Self::Stalled
                | Self::TimeoutHeaders
                | Self::TimeoutFirstContent
                | Self::TimeoutIdle
                | Self::TimeoutTotal
        )
    }

    /// Whether the client is at fault, which the service level leaves out: a malformed or unauthorized request, one
    /// the engine answered 4xx, an upload too slow, a tenant over its own bound, a client that stopped reading.
    pub const fn clients_fault(self) -> bool {
        matches!(
            self,
            Self::Invalid
                | Self::UpstreamClientError
                | Self::TimeoutUpload
                | Self::RefusedTenant
                | Self::Stalled
        )
    }
}

labels! {
    /// The engine's state, as the gateway's canary and its requests find it ([`crate::canary`]).
    pub(crate) enum EngineState {
        /// No inference has succeeded yet.
        Warming = "warming",
        /// Inference succeeds.
        Serving = "serving",
        /// The canary failed `degraded_after` times in a row with nothing succeeding.
        Degraded = "degraded",
        /// The gateway is draining.
        Drained = "drained",
    }
}

labels! {
    /// Why the gateway ended an event stream with an error event: its `type`.
    pub(crate) enum ErrorEvent {
        /// The upstream broke the stream off.
        Upstream = "upstream_unavailable",
        /// A draining gateway cut a background stream: the client may send it again.
        Draining = "draining",
        /// A deadline passed while the upstream streamed: it stopped sending, or the request ran too long.
        Timeout = "upstream_timeout",
    }
}

impl ErrorEvent {
    /// Its `code`: the HTTP status it stands for.
    pub const fn code(self) -> u16 {
        match self {
            Self::Upstream => 502,
            Self::Draining => 503,
            Self::Timeout => 504,
        }
    }
}

labels! {
    /// Why an upstream request failed.
    pub(crate) enum UpstreamError {
        /// No connection could be made.
        Connect = "connect",
        /// The connection failed before the response headers arrived.
        Request = "request",
        /// A deadline passed while the gateway waited on the upstream.
        Timeout = "timeout",
        /// The response body broke off.
        Body = "body",
    }
}
