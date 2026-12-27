//! The relay of a response: a pump task reads the upstream body into a bounded channel, and the client's response body
//! reads the channel.
//!
//! The channel is the backpressure: while it is full the pump does not read the upstream, and if it stays full for the
//! stall timeout the pump ends both sides. A client that goes away drops its body, the pump sees the channel close and
//! drops the upstream body, and vLLM aborts a request whose connection closes. The pump also ends the response at the
//! request's deadlines, at a drain's cut, and when the admission policy sheds the request.
//!
//! A response cut short never ends cleanly: the client's body ends with an error, on an event stream after an error
//! event. The upstream is let go before that event waits for room in a slow client's channel.

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, ready};
use std::time::{Duration, Instant};

use axum::body::Body;
use bytes::Bytes;
use http_body::Frame;
use http_body_util::BodyExt;
use hyper::body::Incoming;
use tokio::sync::mpsc;
use tokio::sync::mpsc::error::TrySendError;

use crate::deadline::Deadlines;
use crate::drain::Cut;
use crate::exchange::Exchange;
use crate::harness::Ticket;
use crate::types::{ErrorEvent, Outcome, UpstreamError};
use crate::upstream::causes;
use crate::usage::Scanner;

/// The relay of one request's response.
pub(crate) struct Relay<B = Incoming> {
    /// The response's body.
    pub upstream: B,
    pub scanner: Scanner,
    pub ex: Exchange,
    pub deadlines: Deadlines,
    pub cut: Cut,
    /// The request's place at the admission point, given back when the response ends.
    pub ticket: Option<Ticket>,
    /// How long the client's channel may stay full.
    pub stall_timeout: Duration,
}

impl Relay {
    /// Starts the relay, and returns the client's body: a channel of `frames`. `first` is the response's first frame if
    /// it was read before the client was answered.
    pub fn start(mut self, first: Option<Bytes>, frames: usize) -> Body {
        let (sender, receiver) = mpsc::channel(frames);
        if let Some(first) = first {
            self.scanner.feed(&first);
            sender
                .try_send(first)
                .expect("a new channel has room for a frame");
        }
        let aborted = Arc::new(AtomicBool::new(false));
        tokio::spawn(self.run(sender, Arc::clone(&aborted)));
        Body::new(ClientBody {
            frames: receiver,
            aborted,
            unflushed: false,
        })
    }
}

impl<B> Relay<B>
where
    B: http_body::Body<Data = Bytes> + Unpin,
    B::Error: std::error::Error + 'static,
{
    /// Relays the response into the `client`'s channel and ends both sides. `aborted` is set before the channel closes
    /// on a response cut short.
    async fn run(mut self, client: mpsc::Sender<Bytes>, aborted: Arc<AtomicBool>) {
        let _active = self.ex.class.map(|c| self.ex.metrics.stream_started(c));
        let end = self.pump(&client).await;
        let Self {
            upstream,
            scanner,
            mut ex,
            ticket,
            stall_timeout,
            ..
        } = self;
        // An unfinished body closes its connection when dropped, which aborts the engine's request: before the event
        // waits for the client.
        drop(upstream);
        if let (Some(event), Some(error), true) = (end.event, &end.error, scanner.is_events()) {
            let frame = error_event(event, error, scanner.at_event_boundary());
            let sent = match event {
                // A drain does not wait for a client that stopped reading.
                ErrorEvent::Draining => client.try_send(frame).is_ok(),
                ErrorEvent::Upstream | ErrorEvent::Timeout => {
                    let sent = tokio::time::timeout(stall_timeout, client.send(frame)).await;
                    matches!(sent, Ok(Ok(())))
                }
            };
            if let (true, Some(class)) = (sent, ex.class) {
                ex.metrics.error_event(class, event);
            }
        }
        if !matches!(end.outcome, Outcome::Completed | Outcome::Cancelled) {
            aborted.store(true, Ordering::Release);
        }
        drop(client);
        ex.summary = scanner.finish();
        ex.error = end.error;
        // The request leaves the admission point once its upstream connection is gone.
        if let Some(mut ticket) = ticket {
            ticket.prompt_tokens = ex.summary.usage.map(|usage| usage.prompt);
        }
        ex.finish(end.outcome);
    }

    /// Relays frame by frame until something ends the response.
    async fn pump(&mut self, client: &mpsc::Sender<Bytes>) -> End {
        loop {
            let (deadline, timeout) = if self.ex.first_byte.is_none() {
                self.deadlines.first_frame()
            } else {
                self.deadlines.next_frame(Instant::now())
            };
            let frame = tokio::select! {
                biased;
                () = client.closed() => return End::of(Outcome::Cancelled),
                () = shed(&mut self.ticket) => return End::of(Outcome::Shed),
                () = self.cut.passed() => {
                    return End::with(ErrorEvent::Draining, Outcome::Drained, self.cut.message());
                }
                () = tokio::time::sleep_until(deadline.into()) => {
                    self.ex.metrics.upstream_error(UpstreamError::Timeout);
                    let message = self.deadlines.message(timeout);
                    return End::with(ErrorEvent::Timeout, Outcome::timeout(timeout), message);
                }
                frame = self.upstream.frame() => frame,
            };
            let data = match frame {
                None => return End::of(Outcome::Completed),
                Some(Ok(frame)) => match frame.into_data() {
                    Ok(data) => data,
                    // Trailers are not relayed; vLLM sends none.
                    Err(_) => continue,
                },
                Some(Err(err)) => {
                    self.ex.metrics.upstream_error(UpstreamError::Body);
                    // A node whose stream broke off is probed at once: its engine may be gone.
                    if let Some(placed) = &self.ex.placed {
                        placed.node.engine.found_broken();
                    }
                    let message = format!("the upstream stream broke off: {}", causes(&err));
                    return End::with(ErrorEvent::Upstream, Outcome::TransportError, message);
                }
            };
            if self.ex.first_byte.is_none() {
                self.ex.began();
                // A realtime request's first byte frees the background work that preempt-resubmit holds back for it.
                if let Some(ticket) = &mut self.ticket {
                    ticket.first_byte();
                }
            }
            let scanned = data.clone();
            match client.try_send(data) {
                Ok(()) => {}
                Err(TrySendError::Closed(_)) => return End::of(Outcome::Cancelled),
                Err(TrySendError::Full(data)) => {
                    if let Err(end) = self.send_when_read(client, data).await {
                        return end;
                    }
                }
            }
            self.scanner.feed(&scanned);
        }
    }

    /// Waits for room in the client's full channel to send `data`, or for what ends the response instead. No event
    /// could reach such a client.
    async fn send_when_read(
        &mut self,
        client: &mpsc::Sender<Bytes>,
        data: Bytes,
    ) -> Result<(), End> {
        let (total, timeout) = self.deadlines.total();
        let sent = tokio::select! {
            biased;
            () = shed(&mut self.ticket) => return Err(End::of(Outcome::Shed)),
            () = self.cut.passed() => {
                let error = Some(self.cut.message());
                return Err(End { error, ..End::of(Outcome::Drained) });
            }
            () = tokio::time::sleep_until(total.into()) => {
                let error = Some(self.deadlines.message(timeout));
                return Err(End { error, ..End::of(Outcome::TimeoutTotal) });
            }
            sent = tokio::time::timeout(self.stall_timeout, client.send(data)) => sent,
        };
        match sent {
            Ok(Ok(())) => Ok(()),
            Ok(Err(_)) => Err(End::of(Outcome::Cancelled)),
            Err(_) => Err(End::of(Outcome::Stalled)),
        }
    }
}

/// How a response ended.
struct End {
    outcome: Outcome,
    /// Why, for its log line and its error event.
    error: Option<String>,
    /// The error event that an event stream ends with.
    event: Option<ErrorEvent>,
}

impl End {
    fn of(outcome: Outcome) -> Self {
        Self {
            outcome,
            error: None,
            event: None,
        }
    }

    /// Cut short, which the client learns from an `event` with the reason.
    fn with(event: ErrorEvent, outcome: Outcome, message: String) -> Self {
        Self {
            outcome,
            error: Some(message),
            event: Some(event),
        }
    }
}

/// The error event of vLLM's own streams, which tells a client why its stream is cut short. After a partial event, a
/// blank line ends that event first.
pub(crate) fn error_event(kind: ErrorEvent, message: &str, at_boundary: bool) -> Bytes {
    let error = serde_json::json!({
        "error": {"message": message, "type": kind.as_str(), "param": null, "code": kind.code()},
    });
    let start = if at_boundary { "" } else { "\n\n" };
    Bytes::from(format!("{start}data: {error}\n\n"))
}

/// Completes when the admission policy sheds the request.
async fn shed(ticket: &mut Option<Ticket>) {
    match ticket {
        Some(ticket) if ticket.sheddable() => ticket.shed().await,
        _ => std::future::pending().await,
    }
}

/// The client's half of a relayed response.
#[derive(Debug)]
struct ClientBody {
    frames: mpsc::Receiver<Bytes>,
    /// Set by the pump before it stops on a stall, a passed deadline, an upstream error, a shed or a drain's cut, so
    /// the client sees an error instead of a clean end: a truncated response must not look complete.
    aborted: Arc<AtomicBool>,
    /// Whether a frame was handed to hyper since it last found the body pending. hyper drops what it has not
    /// written when a body errors, so an abort waits one poll, in which hyper writes out the last frames, such as
    /// the error event.
    unflushed: bool,
}

#[derive(Debug)]
struct StreamAborted;

impl std::fmt::Display for StreamAborted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the upstream response was aborted")
    }
}

impl std::error::Error for StreamAborted {}

impl http_body::Body for ClientBody {
    type Data = Bytes;
    type Error = StreamAborted;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, StreamAborted>>> {
        let polled = self.frames.poll_recv(cx);
        if polled.is_pending() {
            self.unflushed = false;
        }
        match ready!(polled) {
            Some(data) => {
                self.unflushed = true;
                Poll::Ready(Some(Ok(Frame::data(data))))
            }
            // The pump stores the flag before it drops the sender, so it is visible once the channel closes.
            None if self.aborted.load(Ordering::Acquire) => {
                if std::mem::take(&mut self.unflushed) {
                    cx.waker().wake_by_ref();
                    return Poll::Pending;
                }
                Poll::Ready(Some(Err(StreamAborted)))
            }
            None => Poll::Ready(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use flatshare_proto::SloClass;
    use http::HeaderValue;
    use tokio::sync::oneshot;

    use super::*;
    use crate::config::ClassConfig;
    use crate::drain::Drain;
    use crate::metrics::Metrics;
    use crate::types::Route;

    /// Longer than any wait the tests allow, so that an upstream let go only after the event's wait fails them.
    const STALL: Duration = Duration::from_secs(10);

    const FRAME: &[u8] = b"data: {\"choices\":[]}\n\n";

    /// An upstream body that the test feeds, and that says when it is dropped: when the engine's request would end.
    struct Upstream {
        frames: mpsc::UnboundedReceiver<Result<Bytes, io::Error>>,
        dropped: Option<oneshot::Sender<Instant>>,
    }

    impl http_body::Body for Upstream {
        type Data = Bytes;
        type Error = io::Error;

        fn poll_frame(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
        ) -> Poll<Option<Result<Frame<Bytes>, io::Error>>> {
            self.frames
                .poll_recv(cx)
                .map(|frame| frame.map(|frame| frame.map(Frame::data)))
        }
    }

    impl Drop for Upstream {
        fn drop(&mut self) {
            if let Some(dropped) = self.dropped.take() {
                let _ = dropped.send(Instant::now());
            }
        }
    }

    type Feed = mpsc::UnboundedSender<Result<Bytes, io::Error>>;

    /// Relays a background event stream with `config`'s deadlines to a client whose channel holds one frame: the feed
    /// of its upstream, the instant its upstream is dropped, and the client's end.
    fn relay(config: &ClassConfig) -> (Feed, oneshot::Receiver<Instant>, mpsc::Receiver<Bytes>) {
        let (feed, frames) = mpsc::unbounded_channel();
        let (dropped, when) = oneshot::channel();
        let metrics = Arc::new(Metrics::unregistered());
        let mut ex = Exchange::new(&metrics, Route::ChatCompletions);
        ex.class = Some(SloClass::Background);
        let relay = Relay {
            upstream: Upstream {
                frames,
                dropped: Some(dropped),
            },
            scanner: Scanner::for_content_type(Some(&HeaderValue::from_static(
                "text/event-stream",
            ))),
            deadlines: Deadlines::new(SloClass::Background, config, ex.received),
            ex,
            cut: Drain::new(Duration::ZERO).cut_for(None),
            ticket: None,
            stall_timeout: STALL,
        };
        let (sender, client) = mpsc::channel(1);
        tokio::spawn(relay.run(sender, Arc::default()));
        (feed, when, client)
    }

    /// How long after `since` the upstream was dropped; fails when it is still held 2 s on, long before `STALL`.
    async fn dropped_after(when: oneshot::Receiver<Instant>, since: Instant) -> Duration {
        let at = tokio::time::timeout(Duration::from_secs(2), when)
            .await
            .expect("the upstream is still held 2 s on")
            .expect("the upstream says when it is dropped");
        at.duration_since(since)
    }

    /// Reads the rest of the client's channel: what was buffered, then the error event, then its close.
    async fn rest(client: &mut mpsc::Receiver<Bytes>) -> Vec<String> {
        let mut frames = Vec::new();
        while let Some(frame) = client.recv().await {
            frames.push(String::from_utf8(frame.to_vec()).unwrap());
        }
        frames
    }

    #[tokio::test]
    async fn a_passed_deadline_lets_the_upstream_go_before_the_error_event_waits() {
        let mut config = ClassConfig::defaults(SloClass::Background);
        config.idle_timeout = Duration::from_millis(100);
        let (feed, when, mut client) = relay(&config);
        // The first frame fills the client's channel, and then the engine goes quiet: the idle deadline passes with
        // no room for the error event.
        feed.send(Ok(Bytes::from_static(FRAME))).unwrap();
        let started = Instant::now();
        let after = dropped_after(when, started).await;
        assert!(
            after >= Duration::from_millis(100) && after < Duration::from_secs(1),
            "the upstream was dropped {after:?} after the start"
        );
        // The client catches up within the stall timeout: the buffered frame, the event, and the end.
        let frames = rest(&mut client).await;
        assert_eq!(frames.len(), 2, "{frames:?}");
        assert_eq!(frames[0].as_bytes(), FRAME);
        assert!(
            frames[1].contains(r#""type":"upstream_timeout""#),
            "{}",
            frames[1]
        );
        drop(feed);
    }

    #[tokio::test]
    async fn a_broken_upstream_is_let_go_before_the_error_event_waits() {
        let (feed, when, mut client) = relay(&ClassConfig::defaults(SloClass::Background));
        feed.send(Ok(Bytes::from_static(FRAME))).unwrap();
        feed.send(Err(io::Error::other("connection reset")))
            .unwrap();
        let started = Instant::now();
        let after = dropped_after(when, started).await;
        assert!(
            after < Duration::from_secs(1),
            "the upstream was dropped {after:?} after the start"
        );
        let frames = rest(&mut client).await;
        assert_eq!(frames.len(), 2, "{frames:?}");
        assert!(
            frames[1].contains(r#""type":"upstream_unavailable""#),
            "{}",
            frames[1]
        );
        assert!(frames[1].contains("connection reset"), "{}", frames[1]);
    }
}
