//! A reload without a gap. On SIGHUP the gateway starts its successor, from the binary at its own path and with its own
//! arguments, so from the build and the configuration on disk now, and hands it copies of the listening sockets as
//! systemd passes them (`LISTEN_FDS`). The successor takes the sockets instead of binding, tells systemd that it is the
//! unit's main process and ready, and sends SIGTERM to its predecessor, which drains as for a stop. Both accept on the
//! same sockets until then, so no connection is refused. A successor that exits, or is not ready within [`TIMEOUT`],
//! changes nothing: the predecessor serves on.
//!
//! The successor counts what its predecessor still holds on the engine ([`crate::ledger`]), and waits, for
//! [`CLOSE_WAIT`] at most, for the predecessor to admit nothing more before it serves.
//!
//! systemd does not watch a main process that was never its child: a stop would send the successor SIGKILL at once. The
//! unit's `ExecStop` waits for the drain instead (`deploy/bin/flatshare-gateway-stop`).

use std::io;
use std::os::fd::{OwnedFd, RawFd};
use std::path::Path;
use std::process::{Child, Command};
use std::time::Duration;

use command_fds::{CommandFdExt, FdMapping};
use nix::sys::signal::{Signal, kill};
use nix::unistd::Pid;
use tokio::signal::unix::{SignalKind, signal};
use tokio::time::Instant;

use crate::ledger::Ledger;
use crate::server::Server;
use crate::systemd;

/// How long a successor has to take over.
const TIMEOUT: Duration = Duration::from_secs(10);

/// How long a successor waits, before it serves, for its predecessor to say that it admits nothing more: it does so as
/// soon as it reads the successor's SIGTERM.
const CLOSE_WAIT: Duration = Duration::from_secs(2);

/// How often the predecessor looks whether its successor exited before taking over.
const POLL: Duration = Duration::from_millis(50);

/// The environment variables that tell a successor which process started it, and where that one's ledger is.
const PREDECESSOR: &str = "FLATSHARE_GATEWAY_PREDECESSOR";
const LEDGER: &str = "FLATSHARE_GATEWAY_LEDGER";

/// The signals that end a gateway or reload it, installed before anything binds so that an early one still counts.
#[derive(Debug)]
pub struct Signals {
    terminate: tokio::signal::unix::Signal,
    interrupt: tokio::signal::unix::Signal,
    hangup: tokio::signal::unix::Signal,
}

impl Signals {
    /// Installs the handlers of SIGTERM, SIGINT and SIGHUP; it needs a Tokio runtime.
    pub fn install() -> io::Result<Self> {
        Ok(Self {
            terminate: signal(SignalKind::terminate())?,
            interrupt: signal(SignalKind::interrupt())?,
            hangup: signal(SignalKind::hangup())?,
        })
    }

    /// For a supervisor that owns one process for its entire lifetime, all three signals stop it.
    pub async fn until_exit(mut self) -> Stopped {
        tokio::select! {
            _ = self.terminate.recv() => (),
            _ = self.interrupt.recv() => (),
            _ = self.hangup.recv() => (),
        }
        Stopped::Stop
    }
}

/// How a gateway's serving ended.
#[derive(Debug, PartialEq, Eq)]
pub enum Stopped {
    /// SIGTERM or SIGINT with no successor running: a stop.
    Stop,
    /// SIGTERM with a successor running: it took over the sockets, or it is still starting and the unit is being
    /// stopped as a whole. Either way the socket files are not this process's to remove.
    HandedOver,
}

/// The process that started this one by a reload, while it is still this process's parent.
fn predecessor() -> Option<i32> {
    let pid: u32 = std::env::var(PREDECESSOR).ok()?.parse().ok()?;
    let parent = std::os::unix::process::parent_id();
    i32::try_from(pid).ok().filter(|_| parent == pid)
}

/// Says that `server`, whose listeners queue connections from now on, is ready to serve: to systemd, and in a reload to
/// the predecessor, which then drains. Returns once a predecessor admits nothing more.
pub async fn ready(server: &Server) {
    let Some(predecessor) = predecessor() else {
        if let Err(err) = systemd::notify("READY=1") {
            tracing::warn!(error = %err, "cannot say that the gateway is ready");
        }
        return;
    };
    // Followed before the predecessor is relieved, so that what it holds counts from the first request on.
    let mut followed = None;
    if let Some(path) = std::env::var_os(LEDGER) {
        let path = Path::new(&path);
        match server.follow(path).await {
            Ok(ledger) => followed = Some(ledger),
            Err(err) => tracing::warn!(
                path = %path.display(),
                error = %err,
                "cannot read the predecessor's ledger; its requests will not count"
            ),
        }
    }
    let relieved = systemd::notify(&format!("MAINPID={}\nREADY=1", std::process::id()))
        .and_then(|()| Ok(kill(Pid::from_raw(predecessor), Signal::SIGTERM)?));
    match relieved {
        Ok(()) => tracing::info!(predecessor, "took over the listening sockets"),
        Err(err) => tracing::warn!(error = %err, "cannot say that the gateway is ready"),
    }
    if let Some(mut followed) = followed
        && tokio::time::timeout(CLOSE_WAIT, followed.closed())
            .await
            .is_err()
    {
        tracing::warn!(
            wait_s = CLOSE_WAIT.as_secs_f64(),
            "the predecessor did not say in time that it admits nothing more; serving anyway"
        );
    }
}

/// Serves the signals until the gateway is to drain: SIGTERM or SIGINT. Each SIGHUP starts a successor on `listeners`,
/// with a channel to the gateway's `ledger`, unless one is starting already.
pub async fn until_stopped(
    mut signals: Signals,
    listeners: Vec<OwnedFd>,
    ledger: Ledger,
) -> Stopped {
    let mut successor: Option<(Child, Instant)> = None;
    let mut poll = tokio::time::interval(POLL);
    loop {
        tokio::select! {
            biased;
            _ = signals.terminate.recv() => break,
            _ = signals.interrupt.recv() => break,
            _ = signals.hangup.recv() => match &successor {
                Some((child, _)) => {
                    tracing::warn!(successor = child.id(), "reload: a successor is starting already");
                }
                None => successor = start(&listeners, &ledger),
            },
            _ = poll.tick(), if successor.is_some() => {
                successor = successor.and_then(|(child, deadline)| still_starting(child, deadline));
            }
        }
    }
    match successor {
        // Dropping a std Child neither kills nor reaps it: systemd sees its exit.
        Some((child, _)) => {
            tracing::info!(
                successor = child.id(),
                "stopping with a successor on the sockets"
            );
            Stopped::HandedOver
        }
        None => Stopped::Stop,
    }
}

/// Starts a successor, and says until when it may take over.
fn start(listeners: &[OwnedFd], ledger: &Ledger) -> Option<(Child, Instant)> {
    // With no ledger the reload goes on, but the successor's bounds and policy count only its own requests.
    let ledger = ledger
        .open(TIMEOUT)
        .inspect_err(
            |err| tracing::warn!(error = %err, "reload: cannot open the ledger for the successor"),
        )
        .ok();
    match spawn(listeners, ledger.as_deref()) {
        Ok(child) => {
            tracing::info!(
                successor = child.id(),
                "reload: started a successor on the listening sockets"
            );
            Some((child, Instant::now() + TIMEOUT))
        }
        Err(err) => {
            tracing::error!(error = %err, "reload failed: cannot start a successor; serving on");
            None
        }
    }
}

/// The successor, unless it exited or its `deadline` to take over passed: then it is reaped, and the gateway serves on.
fn still_starting(mut child: Child, deadline: Instant) -> Option<(Child, Instant)> {
    if let Ok(Some(status)) = child.try_wait() {
        tracing::error!(
            successor = child.id(),
            status = %status,
            "reload failed: the successor exited before it took over; serving on"
        );
        return None;
    }
    if Instant::now() < deadline {
        return Some((child, deadline));
    }
    tracing::error!(
        successor = child.id(),
        timeout_s = TIMEOUT.as_secs_f64(),
        "reload failed: the successor did not take over in time; stopped it; serving on"
    );
    let _ = child.kill();
    let _ = child.wait();
    None
}

/// Starts a process from this one's binary path and arguments, with `listeners` from fd 3 on.
fn spawn(listeners: &[OwnedFd], ledger: Option<&Path>) -> io::Result<Child> {
    let mut args = std::env::args_os();
    let program = args
        .next()
        .ok_or_else(|| io::Error::other("no argv[0] to start the successor from"))?;
    let mut mappings = Vec::with_capacity(listeners.len());
    for (index, listener) in listeners.iter().enumerate() {
        mappings.push(FdMapping {
            parent_fd: listener.try_clone()?,
            child_fd: 3 + RawFd::try_from(index).map_err(io::Error::other)?,
        });
    }
    let mut command = Command::new(program);
    command
        .args(args)
        .env("LISTEN_FDS", listeners.len().to_string())
        .env_remove("LISTEN_PID")
        .env_remove("LISTEN_FDNAMES")
        .env(PREDECESSOR, std::process::id().to_string())
        .env_remove(LEDGER)
        .fd_mappings(mappings)
        .map_err(io::Error::other)?;
    if let Some(ledger) = ledger {
        command.env(LEDGER, ledger);
    }
    command.spawn()
}
