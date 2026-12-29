//! Listeners and the process lifecycle: bind every listener, serve its routes ([`crate::routes`]), and drain on
//! shutdown.

use std::fmt::Display;
use std::future::{Future, IntoFuture};
use std::io;
use std::os::fd::{AsFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::serve::ListenerExt;
use prometheus_client::registry::Registry;
use tokio::net::{TcpListener, UnixListener};
use tokio::sync::watch;
use tokio::task::JoinSet;

mod unix;

use self::unix::{SocketFile, bind_unix};
use crate::config::{Config, ListenAddr};
use crate::handover::Stopped;
use crate::ledger::{self, Followed, Ledger};
use crate::metrics;
use crate::nodes::Closing;
use crate::routes;
use crate::state::{App, Engines, Shared};
use crate::systemd::Inherited;

/// How long a gateway that has stopped accepting goes on serving its connections before it closes the idle ones: the
/// last ones it accepted have yet to send their request.
const SETTLE: Duration = Duration::from_millis(100);

/// A gateway with every listener bound.
#[derive(Debug)]
pub struct Server {
    shared: Arc<Shared>,
    /// Each listener, and the tenant it names.
    listeners: Vec<(Listener, Option<usize>)>,
    /// How many of them it inherited.
    inherited: usize,
    /// The socket files it bound itself, removed when it stops unless a successor serves them.
    sockets: Vec<SocketFile>,
}

#[derive(Debug)]
enum Listener {
    Tcp(TcpListener),
    Unix(UnixListener, PathBuf),
}

impl Server {
    /// Takes each configured listener from `inherited`, the socket of the same address, and binds the others. Nothing
    /// is served until [`Server::run`]. An inherited socket that no listener names is an error: nothing would accept on
    /// it.
    pub async fn bind(mut config: Config, inherited: Inherited) -> io::Result<Self> {
        let given = inherited.len();
        let (listeners, sockets) = bind_listeners(&config, inherited).await?;
        // A private client asking where to connect needs the bound port, even on port zero.
        for (listen, (listener, _)) in config.listeners.iter_mut().zip(&listeners) {
            if let Listener::Tcp(tcp) = listener {
                listen.addr = ListenAddr::Tcp(tcp.local_addr()?);
            }
        }
        Ok(Self {
            shared: Arc::new(Shared::new(config)),
            listeners,
            inherited: given,
            sockets,
        })
    }

    /// The gateway's metrics, readable in process before it serves and after it stops.
    pub fn metrics(&self) -> MetricsReader {
        MetricsReader(Arc::clone(&self.shared.registry))
    }

    /// Copies of the listening sockets, in configuration order, for a successor to take over.
    pub fn listener_fds(&self) -> io::Result<Vec<OwnedFd>> {
        self.listeners
            .iter()
            .map(|(listener, _)| match listener {
                Listener::Tcp(listener) => listener.as_fd().try_clone_to_owned(),
                Listener::Unix(listener, _) => listener.as_fd().try_clone_to_owned(),
            })
            .collect()
    }

    /// What the gateway holds on its engine, for a reload's successor to count.
    pub fn ledger(&self) -> Ledger {
        Ledger(Arc::downgrade(&self.shared))
    }

    /// Counts what the predecessor whose ledger is at `path` holds with this gateway's own, until it exits.
    pub async fn follow(&self, path: &Path) -> io::Result<Followed> {
        ledger::follow(path, Arc::downgrade(&self.shared)).await
    }

    /// Where the listeners are bound, in configuration order, with the assigned port for TCP port 0.
    pub fn local_addrs(&self) -> io::Result<Vec<ListenAddr>> {
        self.listeners
            .iter()
            .map(|(listener, _)| match listener {
                Listener::Tcp(listener) => listener.local_addr().map(ListenAddr::Tcp),
                Listener::Unix(_, path) => Ok(ListenAddr::Unix(path.clone())),
            })
            .collect()
    }

    /// Serves until `shutdown` says how the gateway stopped, then accepts nothing more and, after [`SETTLE`], lets the
    /// requests in flight end, for up to the drain timeout; the background ones are cut `background_drain_s` into it.
    pub async fn run(self, shutdown: impl Future<Output = Stopped>) {
        self.log_start();
        let shared = &self.shared;
        // Dropping `accept` ends the accepting, and dropping `stop` closes each connection as its request ends.
        let (accept, accepting) = watch::channel(());
        let (stop, stopped) = watch::channel(());
        let mut serving = JoinSet::new();
        for (listener, listener_tenant) in self.listeners {
            let router = routes::router(App {
                shared: Arc::clone(shared),
                listener_tenant,
                private: matches!(listener, Listener::Unix(..)),
                paired: false,
            });
            let accepting = accepting.clone();
            let stopped = dropped(stopped.clone());
            match listener {
                Listener::Tcp(listener) => {
                    let listener = listener.tap_io(|stream| {
                        if let Err(err) = stream.set_nodelay(true) {
                            tracing::debug!(error = %err, "cannot set TCP_NODELAY");
                        }
                    });
                    serving.spawn(serve(listener, accepting, router, stopped));
                }
                Listener::Unix(listener, _) => {
                    serving.spawn(serve(listener, accepting, router, stopped));
                }
            }
        }
        let how = shutdown.await;
        match &shared.engines {
            Engines::One(engine) => engine.health.drain(),
            Engines::Nodes(nodes) => nodes.drain(),
        }
        let timeout = shared.config.drain_timeout;
        let grace = shared.config.background_drain;
        tracing::info!(
            drain_timeout_s = timeout.as_secs_f64(),
            background_drain_s = grace.as_secs_f64(),
            "shutting down: no new connections; draining in-flight requests"
        );
        drop(accept);
        tokio::time::sleep(SETTLE).await;
        drop(stop);
        match how {
            Stopped::HandedOver => {
                shared.close();
                tracing::info!(
                    "handed over: admitting nothing more; the successor counts this gateway's requests until it exits"
                );
            }
            // No gateway serves after this one, so a request that a covering node holds back is answered now, to be
            // sent again, rather than left waiting for the drain's timeout.
            Stopped::Stop => {
                if let Some(nodes) = shared.nodes() {
                    nodes.close(Closing::Stopping);
                }
            }
        }
        let drain = async {
            let drained = async { while serving.join_next().await.is_some() {} };
            tokio::pin!(drained);
            if tokio::time::timeout(grace, &mut drained).await.is_err() {
                tracing::info!(
                    "background_drain_s reached: cutting the background requests still in flight"
                );
                shared.drain.cut();
                drained.await;
            }
        };
        if tokio::time::timeout(timeout, drain).await.is_err() {
            tracing::warn!("drain timeout reached; stopping with requests in flight");
        }
        if how == Stopped::HandedOver {
            ledger::told(shared).await;
            self.sockets.into_iter().for_each(SocketFile::keep);
        }
    }

    fn log_start(&self) {
        let shared = &self.shared;
        let listeners = self.local_addrs().unwrap_or_default();
        match &shared.engines {
            Engines::One(engine) => tracing::info!(
                upstream = %engine.upstream.addr(),
                listeners = ?listeners,
                inherited = self.inherited,
                admission = ?shared.admission.as_ref().map(|admission| admission.policy()),
                "flatshare-gateway serving"
            ),
            Engines::Nodes(nodes) => {
                let names: Vec<&str> = nodes.list.iter().map(|node| &*node.name).collect();
                tracing::info!(
                    nodes = ?names,
                    listeners = ?listeners,
                    inherited = self.inherited,
                    "flatshare-gateway serving"
                );
            }
        }
    }
}

/// Every configured listener, in configuration order, with the tenant it names, and the socket files bound here. Every
/// inherited socket is matched before anything is bound, so that a start that fails changes nothing.
async fn bind_listeners(
    config: &Config,
    mut inherited: Inherited,
) -> io::Result<(Vec<(Listener, Option<usize>)>, Vec<SocketFile>)> {
    let mut listeners = Vec::with_capacity(config.listeners.len());
    let mut sockets = Vec::new();
    let taken: Vec<_> = config
        .listeners
        .iter()
        .map(|listen| match &listen.addr {
            ListenAddr::Tcp(addr) => (inherited.take_tcp(*addr), None),
            ListenAddr::Unix(path) => (None, inherited.take_unix(path)),
        })
        .collect();
    inherited.none_left()?;
    for (listen, taken) in config.listeners.iter().zip(taken) {
        let listener = match (&listen.addr, taken) {
            (ListenAddr::Tcp(_), (Some(listener), _)) => {
                listener.set_nonblocking(true)?;
                Listener::Tcp(TcpListener::from_std(listener)?)
            }
            (ListenAddr::Tcp(addr), _) => {
                let bound = TcpListener::bind(addr).await;
                Listener::Tcp(bound.map_err(|err| context(err, addr))?)
            }
            (ListenAddr::Unix(path), (_, Some(listener))) => {
                listener.set_nonblocking(true)?;
                Listener::Unix(UnixListener::from_std(listener)?, path.clone())
            }
            (ListenAddr::Unix(path), _) => {
                let (listener, file) = bind_unix(path).await?;
                sockets.push(file);
                Listener::Unix(listener, path.clone())
            }
        };
        let tenant = listen
            .tenant
            .as_ref()
            .and_then(|name| config.tenants.iter().position(|t| t.name == *name));
        listeners.push((listener, tenant));
    }
    Ok((listeners, sockets))
}

fn serve<L>(
    listener: L,
    accepting: watch::Receiver<()>,
    router: Router,
    stopped: impl Future<Output = ()> + Send + 'static,
) -> impl Future<Output = io::Result<()>> + Send
where
    L: axum::serve::Listener,
    L::Addr: std::fmt::Debug,
{
    let listener = Accepting {
        listener,
        accepting,
    };
    axum::serve(listener, router)
        .with_graceful_shutdown(stopped)
        .into_future()
}

/// Completes once the channel's sender is dropped.
async fn dropped(mut channel: watch::Receiver<()>) {
    let _ = channel.changed().await;
}

/// A listener that accepts until the sender of `accepting` is dropped. axum's own shutdown ends the accepting and
/// closes the connections without a request in one step, and so those it has just accepted.
struct Accepting<L> {
    listener: L,
    accepting: watch::Receiver<()>,
}

impl<L: axum::serve::Listener> axum::serve::Listener for Accepting<L> {
    type Io = L::Io;
    type Addr = L::Addr;

    async fn accept(&mut self) -> (L::Io, L::Addr) {
        tokio::select! {
            biased;
            () = dropped(self.accepting.clone()) => std::future::pending().await,
            accepted = self.listener.accept() => accepted,
        }
    }

    fn local_addr(&self) -> io::Result<L::Addr> {
        self.listener.local_addr()
    }
}

/// A gateway's metrics, read in process ([`Server::metrics`]).
#[derive(Clone, Debug)]
pub struct MetricsReader(Arc<Registry>);

impl MetricsReader {
    /// What `GET /metrics` answers.
    pub fn encode(&self) -> String {
        metrics::render(&self.0)
    }
}

fn context(err: io::Error, what: impl Display) -> io::Error {
    io::Error::new(err.kind(), format!("{what}: {err}"))
}
