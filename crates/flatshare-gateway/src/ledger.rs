//! What a gateway holds on its engine, for a reload's successor to count with its own: while the predecessor drains,
//! both serve the same engine, and each would otherwise bound and admit as if it were alone.
//!
//! The predecessor closes as it hands its sockets over: it admits nothing more, and its waiting requests get 503, so
//! that their clients send them again to the successor. What it still holds only shrinks, and it tells the successor
//! each time, until it exits. The successor waits for it to close before it serves, so that no request reaches both.
//!
//! The channel is a Unix socket in a fresh directory of mode 700, whose path the successor finds in its environment
//! ([`crate::handover`]). The predecessor writes one line of JSON, a [`Load`], for each change; the connection closing
//! means that nothing is held. A successor of another build takes what it knows of a line, and the rest as nothing. A
//! gateway that hands over does not exit before it has written the line that closes it ([`told`]).

use std::collections::HashSet;
use std::io;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};
use std::time::Duration;

use flatshare_core::admission;
use serde::{Deserialize, Serialize};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::watch;

use crate::intake;
use crate::nodes::handover::Handed;
use crate::state::Shared;

/// What a gateway holds on its engine: one line of the ledger.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Load {
    /// Its requests past the intake.
    pub intake: intake::Held,
    /// What its admission point holds, if it has one.
    pub admission: Option<admission::Held>,
    /// Whether it admits nothing more.
    pub closed: bool,
    /// With `[[nodes]]`, once it is closed: its nodes' verdicts and its sessions' placements, which the successor takes
    /// over, so that a reload moves no session. A request still uploading then is placed in a later line.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nodes: Option<Handed>,
}

impl Load {
    /// What a successor's admission point counts of this load. A gateway without one admitted every request it took in.
    pub fn admitted(&self) -> admission::Held {
        let classes = &self.intake.classes;
        self.admission.unwrap_or_else(|| admission::Held {
            admitted: classes.map(|n| u32::try_from(n).unwrap_or(u32::MAX)),
            ..Default::default()
        })
    }
}

/// A gateway's ledger, for its successors ([`crate::Server::ledger`]).
#[derive(Clone, Debug)]
pub struct Ledger(pub(crate) Weak<Shared>);

impl Ledger {
    /// Opens a channel for one successor, which has `wait` to connect. Returns the path to give it.
    pub fn open(&self, wait: Duration) -> io::Result<PathBuf> {
        let channel = Channel::bind()?;
        let path = channel.path.clone();
        let untold = Untold::new(&self.0);
        tokio::spawn(serve(channel, self.0.clone(), wait, untold));
        Ok(path)
    }
}

/// How long a gateway that hands over waits, before it exits, for its successor to be told.
const TELL_WAIT: Duration = Duration::from_secs(2);

/// Completes once every successor with a channel has been told that the gateway is closed, or is gone, within
/// [`TELL_WAIT`]. An idle gateway has nothing else to wait for, and its successor would find no placements.
pub(crate) async fn told(shared: &Shared) {
    let mut untold = shared.untold.subscribe();
    let told = untold.wait_for(|&successors| successors == 0);
    if tokio::time::timeout(TELL_WAIT, told).await.is_err() {
        tracing::warn!(
            wait_s = TELL_WAIT.as_secs_f64(),
            "the successor did not read the ledger in time; it takes over no placements"
        );
    }
}

/// A successor that has not been told yet that the gateway is closed, counted until this is dropped.
#[derive(Debug)]
struct Untold(Weak<Shared>);

impl Untold {
    fn new(shared: &Weak<Shared>) -> Self {
        if let Some(shared) = shared.upgrade() {
            shared.untold.send_modify(|successors| *successors += 1);
        }
        Self(shared.clone())
    }
}

impl Drop for Untold {
    fn drop(&mut self) {
        if let Some(shared) = self.0.upgrade() {
            shared.untold.send_modify(|successors| *successors -= 1);
        }
    }
}

/// The predecessor's end: a listening socket in a directory of its own, both removed when it is dropped.
#[derive(Debug)]
struct Channel {
    dir: PathBuf,
    path: PathBuf,
    listener: UnixListener,
}

impl Channel {
    fn bind() -> io::Result<Self> {
        let base = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|dir| dir.is_absolute())
            .unwrap_or_else(std::env::temp_dir);
        // Created with its mode, and only if it does not exist, so that no other user can ever connect.
        let id = &crate::util::random_hex()[..16];
        let dir = base.join(format!("flatshare-gateway-ledger-{id}"));
        std::fs::DirBuilder::new().mode(0o700).create(&dir)?;
        let path = dir.join("ledger.sock");
        let listener = UnixListener::bind(&path).inspect_err(|_| {
            let _ = std::fs::remove_dir(&dir);
        })?;
        Ok(Self {
            dir,
            path,
            listener,
        })
    }
}

impl Drop for Channel {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_dir(&self.dir);
    }
}

/// Sends the successor that connects within `wait` a [`Load`] whenever what the gateway holds changes, until the
/// successor goes or the gateway exits.
async fn serve(channel: Channel, shared: Weak<Shared>, wait: Duration, untold: Untold) {
    let accepted = tokio::time::timeout(wait, channel.listener.accept()).await;
    drop(channel);
    let Ok(Ok((stream, _))) = accepted else {
        return;
    };
    let Some(changed) = shared.upgrade().map(|shared| Arc::clone(&shared.changed)) else {
        return;
    };
    let mut untold = Some(untold);
    let mut sent: Option<Load> = None;
    let mut buf = [0; 64];
    loop {
        // Enabled before the load is read, so that a change between the two wakes the next wait.
        let notified = changed.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        let Some(load) = shared.upgrade().map(|shared| shared.load()) else {
            return;
        };
        if sent.as_ref() != Some(&load) {
            let mut line = serde_json::to_vec(&load).expect("a load serializes");
            line.push(b'\n');
            if write_all(&stream, &line).await.is_err() {
                return;
            }
            if load.closed {
                drop(untold.take());
            }
            sent = Some(load);
        }
        tokio::select! {
            () = &mut notified => {}
            // The successor sends nothing: a read that ends is the successor gone.
            read = read_some(&stream, &mut buf) => if !matches!(read, Ok(n) if n > 0) {
                return;
            },
        }
    }
}

/// Writes all of `bytes`.
async fn write_all(stream: &UnixStream, mut bytes: &[u8]) -> io::Result<()> {
    while !bytes.is_empty() {
        stream.writable().await?;
        match stream.try_write(bytes) {
            Ok(n) => bytes = &bytes[n..],
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

/// Reads what has arrived into `buf`, once some has: 0 at the end of the stream.
async fn read_some(stream: &UnixStream, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        stream.readable().await?;
        match stream.try_read(buf) {
            Ok(n) => return Ok(n),
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
            Err(err) => return Err(err),
        }
    }
}

/// A predecessor whose ledger is read ([`crate::Server::follow`]).
#[derive(Debug)]
pub struct Followed(watch::Receiver<bool>);

impl Followed {
    /// Completes once the predecessor admits nothing more, or is gone.
    pub async fn closed(&mut self) {
        let _ = self.0.wait_for(|closed| *closed).await;
    }
}

/// Connects to a predecessor's ledger at `path` and counts what it holds with `shared`'s own until it exits.
pub(crate) async fn follow(path: &Path, shared: Weak<Shared>) -> io::Result<Followed> {
    let stream = UnixStream::connect(path).await?;
    let (closed, followed) = watch::channel(false);
    tokio::spawn(read(stream, shared, closed));
    Ok(Followed(followed))
}

/// The longest line, which holds every session's placement in at most a few hundred bytes each.
const MAX_LINE: usize = 4 << 20;

async fn read(stream: UnixStream, shared: Weak<Shared>, closed: watch::Sender<bool>) {
    let mut pending = Vec::new();
    let mut buf = [0; 4096];
    let mut named = HashSet::new();
    'stream: loop {
        let n = match read_some(&stream, &mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        pending.extend_from_slice(&buf[..n]);
        while let Some(end) = pending.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = pending.drain(..=end).collect();
            let Some(shared) = shared.upgrade() else {
                return;
            };
            match serde_json::from_slice::<Load>(&line) {
                Ok(mut load) => {
                    if let Some(nodes) = &mut load.nodes {
                        nodes.keep_new(&mut named);
                    }
                    shared.set_predecessor(&load);
                    if load.closed {
                        closed.send_replace(true);
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "the predecessor's ledger sent a line that is not a load"
                    );
                    break 'stream;
                }
            }
        }
        if pending.len() > MAX_LINE {
            tracing::warn!(
                max_bytes = MAX_LINE,
                "the predecessor's ledger sent a line too long"
            );
            break;
        }
    }
    if let Some(shared) = shared.upgrade() {
        shared.set_predecessor(&Load::default());
    }
    closed.send_replace(true);
    tracing::info!("the predecessor is gone: its requests no longer count with this gateway's");
}

#[cfg(test)]
mod tests {
    use flatshare_core::admission::Turns;
    use flatshare_proto::{SessionId, SloClass};

    use super::*;
    use crate::nodes::handover::{HandedNode, HandedSession};
    use crate::nodes::node::Verdict;

    /// The lines are between two builds of the gateway: their spelling stays.
    #[test]
    fn a_load_is_one_line_of_json_that_reads_back() {
        let load = Load {
            intake: intake::Held {
                in_flight: 3,
                classes: [1, 0, 2],
                tenants: [("agents".to_owned(), 2), ("voice".to_owned(), 1)].into(),
                body_bytes: 4096,
            },
            admission: Some(admission::Held {
                admitted: [1, 0, 2],
                background_tokens: 9000,
                realtime_pending: 1,
                turns: Turns {
                    speaking: 1,
                    critical: 0,
                },
            }),
            closed: true,
            nodes: Some(Handed {
                nodes: vec![HandedNode {
                    name: "a".into(),
                    verdict: Verdict::Unhealthy,
                }],
                sessions: vec![HandedSession {
                    tenant: "voice".into(),
                    session: SessionId::new("call-1").unwrap(),
                    node: "b".into(),
                    class: SloClass::Realtime,
                    trusted: true,
                    moved_from: Some("a".into()),
                }],
            }),
        };
        let line = r#"{"intake":{"in_flight":3,"classes":[1,0,2],"tenants":{"agents":2,"voice":1},"body_bytes":4096},"admission":{"admitted":[1,0,2],"background_tokens":9000,"realtime_pending":1,"speaking":1,"critical":0},"closed":true,"nodes":{"nodes":[{"name":"a","verdict":"unhealthy"}],"sessions":[{"tenant":"voice","session":"call-1","node":"b","class":"realtime","trusted":true,"moved_from":"a"}]}}"#;
        assert_eq!(serde_json::to_string(&load).unwrap(), line);
        assert_eq!(serde_json::from_str::<Load>(line).unwrap(), load);
        assert_eq!(load.admitted().admitted, [1, 0, 2]);
    }

    #[test]
    fn a_load_takes_what_a_line_lacks_as_nothing() {
        let line = r#"{"intake":{"in_flight":2,"classes":[0,1,1]}}"#;
        let load: Load = serde_json::from_str(line).unwrap();
        assert!(!load.closed && load.nodes.is_none());
        // Without an admission point, every request taken in was admitted.
        assert_eq!(load.admitted().admitted, [0, 1, 1]);
    }
}
