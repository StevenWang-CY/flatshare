//! The binary as its systemd unit runs it: on the listening sockets of `flatshare-gateway.socket` (`LISTEN_FDS`, from
//! fd 3 on), telling the manager when it is ready (`NOTIFY_SOCKET`), reloading on SIGHUP, which hands the sockets to a
//! successor, and stopping on SIGTERM. The bounds of the intake, of an admission policy and of the nodes' slots hold
//! over both processes of a reload.

use std::net::{SocketAddr, TcpListener};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use command_fds::{CommandFdExt, FdMapping};
use flatshare_gateway::handover::Stopped;
use flatshare_gateway::{Inherited, Server};
use nix::sys::signal::{Signal, kill};
use nix::unistd::Pid;
use tokio::net::UnixDatagram;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use crate::common::*;
use crate::sockets::early_client;

const PREDECESSORS: &str = "flatshare_gateway_predecessor_in_flight";

/// What systemd provides the gateway's unit: the sockets of `flatshare-gateway.socket`, its configuration file, and the
/// manager's end of `NOTIFY_SOCKET`.
struct Unit {
    tcp: SocketAddr,
    socket: PathBuf,
    config: PathBuf,
    log: PathBuf,
    manager: UnixDatagram,
    manager_path: PathBuf,
}

impl Unit {
    /// Binds the sockets, as the socket unit does, and writes the configuration, `top` as in [`config_toml`].
    fn new(top: &str) -> (Self, TcpListener, UnixListener) {
        let tcp = TcpListener::bind(ANY_PORT).unwrap();
        let socket = socket_path();
        let unix = UnixListener::bind(&socket).unwrap();
        let manager_path = socket_path();
        let unit = Self {
            tcp: tcp.local_addr().unwrap(),
            config: socket.with_extension("toml"),
            log: socket.with_extension("log"),
            socket,
            manager: UnixDatagram::bind(&manager_path).unwrap(),
            manager_path,
        };
        let toml = config_toml(&unit.tcp.to_string(), &unit.socket, top);
        std::fs::write(&unit.config, toml).unwrap();
        (unit, tcp, unix)
    }

    /// A gateway of `top` that runs on the unit's sockets, ready.
    async fn running(top: &str) -> (Self, Process) {
        let (unit, tcp, unix) = Self::new(top);
        let gateway = unit.start(Some((tcp, unix)));
        unit.ready().await;
        (unit, gateway)
    }

    /// Starts the gateway, on the sockets if there are any, its log in the unit's file.
    fn start(&self, sockets: Option<(TcpListener, UnixListener)>) -> Process {
        self.start_with(sockets, &[])
    }

    fn start_with(&self, sockets: Option<(TcpListener, UnixListener)>, args: &[&str]) -> Process {
        let mut command = Command::new(env!("CARGO_BIN_EXE_flatshare-gateway"));
        command
            .args(args)
            .arg("--config")
            .arg(&self.config)
            .env_remove("LISTEN_FDS")
            .env_remove("LISTEN_PID")
            .env("NOTIFY_SOCKET", &self.manager_path)
            .stdout(Stdio::from(std::fs::File::create(&self.log).unwrap()));
        if let Some((tcp, unix)) = sockets {
            let mapped = |parent_fd, child_fd| FdMapping {
                parent_fd,
                child_fd,
            };
            let fds = vec![
                mapped(OwnedFd::from(tcp), 3),
                mapped(OwnedFd::from(unix), 4),
            ];
            command.env("LISTEN_FDS", "2").fd_mappings(fds).unwrap();
        }
        // The command, which holds the test's copies of the sockets, goes with this scope.
        let child = command.spawn().unwrap();
        Process {
            pid: child.id(),
            child: Some(child),
        }
    }

    /// The next notification the manager gets, if one comes within `seconds`: many, for a process that starts, as macOS
    /// first scans a new binary.
    async fn notified(&self, seconds: u64) -> Option<String> {
        let mut buf = [0; 512];
        let received = self.manager.recv(&mut buf);
        let received = tokio::time::timeout(Duration::from_secs(seconds), received).await;
        let n = received.ok()?.unwrap();
        Some(String::from_utf8(buf[..n].to_vec()).unwrap())
    }

    async fn ready(&self) {
        let notified = self.notified(30).await;
        let log = || std::fs::read_to_string(&self.log);
        assert_eq!(notified.as_deref(), Some("READY=1"), "{:?}", log());
    }

    /// Reloads `gateway`: the successor, once it has taken over.
    async fn reload(&self, gateway: &Process) -> Process {
        gateway.signal(Signal::SIGHUP);
        let notified = self.notified(30).await;
        let notified = notified.expect("the successor's notification");
        let pid = notified
            .strip_prefix("MAINPID=")
            .and_then(|rest| rest.strip_suffix("\nREADY=1"))
            .unwrap_or_else(|| panic!("{notified:?}"));
        let pid = pid.parse().unwrap();
        assert_ne!(pid, gateway.pid);
        Process { pid, child: None }
    }

    fn targets(&self) -> [Target; 2] {
        [Target::Tcp(self.tcp), Target::Unix(self.socket.clone())]
    }
}

impl Drop for Unit {
    fn drop(&mut self) {
        for file in [&self.socket, &self.config, &self.log, &self.manager_path] {
            let _ = std::fs::remove_file(file);
        }
    }
}

/// A gateway process, killed when the test ends if it still runs. A successor is no child of the test's.
struct Process {
    pid: u32,
    child: Option<Child>,
}

impl Process {
    fn pid(&self) -> Pid {
        Pid::from_raw(i32::try_from(self.pid).unwrap())
    }

    fn signal(&self, signal: Signal) {
        kill(self.pid(), signal).unwrap();
    }

    /// Whether it has exited; a child, with success.
    fn has_exited(&mut self) -> bool {
        let Some(child) = &mut self.child else {
            return kill(self.pid(), None).is_err();
        };
        let status = child.try_wait().unwrap();
        assert!(status.is_none_or(|status| status.success()), "{status:?}");
        status.is_some()
    }

    async fn exited(mut self) {
        let gone = async {
            while !self.has_exited() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        soon(gone).await;
    }

    async fn stop(self) {
        self.signal(Signal::SIGTERM);
        self.exited().await;
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = kill(self.pid(), Signal::SIGKILL);
    }
}

/// The status `GET /v1/models` gets on a new connection, or why it got none.
async fn models(target: &Target) -> Result<u16, String> {
    let reply = try_call(target, request("GET", "/v1/models", &[BENCH_AUTH], "")).await;
    reply
        .map(|reply| reply.status.as_u16())
        .map_err(|err| err.to_string())
}

/// A request on a new connection every 20 ms, on the TCP port and the Unix socket in turn, until `stop`: when each was
/// sent, and what it got.
fn probe(
    targets: [Target; 2],
    mut stop: oneshot::Receiver<()>,
) -> JoinHandle<Vec<(Instant, Result<u16, String>)>> {
    tokio::spawn(async move {
        let mut seen = Vec::new();
        for target in targets.iter().cycle() {
            seen.push((Instant::now(), models(target).await));
            let pause = Duration::from_millis(20);
            if tokio::time::timeout(pause, &mut stop).await.is_ok() {
                break;
            }
        }
        seen
    })
}

fn upstream(mock: &Mock, top: &str) -> String {
    format!("upstream = \"{}\"\n{top}", mock.upstream)
}

#[tokio::test]
async fn the_binary_serves_the_sockets_systemd_passes_and_says_when_it_is_ready() {
    let mock = Mock::start(Script::Json("{}")).await;
    let (unit, tcp, unix) = Unit::new(&upstream(&mock, ""));
    let early = early_client(unit.tcp);
    let gateway = unit.start(Some((tcp, unix)));
    unit.ready().await;
    let answer = tokio::task::spawn_blocking(|| early.join().unwrap());
    let answer = answer.await.unwrap();
    assert!(answer.starts_with("HTTP/1.1 200 OK\r\n"), "{answer}");
    let [_, voice] = unit.targets();
    assert_eq!(chat(&voice, &[]).await.status, 200);
    assert_eq!(mock.last().header("x-vllm-priority"), Some("0"));
    gateway.stop().await;
    assert!(unit.socket.exists(), "the socket unit's file stays");
}

#[tokio::test]
async fn a_talk_owned_gateway_stops_on_hangup_without_a_successor() {
    let mock = Mock::start_unix(Script::Json("{}")).await;
    let (unit, tcp, unix) = Unit::new(&upstream(&mock, ""));
    let gateway = unit.start_with(Some((tcp, unix)), &["--no-reload"]);
    unit.ready().await;
    gateway.signal(Signal::SIGHUP);
    gateway.exited().await;
    assert!(TcpListener::bind(unit.tcp).is_ok());
}

#[tokio::test]
async fn a_paired_talk_does_not_follow_the_path_to_a_new_socket() {
    let path = socket_path();
    let old = Mock::start_unix_at(&path, Script::Json("{}")).await;
    let gw = Gateway::start(&old, "").await;
    let info = get(&gw.unix, "/ready?local", &[BENCH_AUTH]).await.json();
    let local = format!("/local/{}{COMPLETIONS}", info["instance"].as_str().unwrap());
    // The first model connection has yet to open. Even a second listener in
    // the same process must not receive the previous talk's request.
    std::fs::rename(&path, socket_path()).unwrap();
    let other = Mock::start_unix_at(&path, Script::Json("{}")).await;
    assert_eq!(post(&gw.tcp, &local, &[BENCH_AUTH], CHAT).await.status, 502);
    assert!(other.requests().is_empty());
    assert!(old.requests().is_empty());
    assert_eq!(
        get(&gw.unix, "/ready?local", &[BENCH_AUTH]).await.status,
        409
    );
    assert_eq!(chat(&gw.tcp, &[BENCH_AUTH]).await.status, 200);
}

#[tokio::test]
async fn a_paired_talk_never_follows_a_reload_to_another_engine() {
    let original = Mock::start_unix(Script::Json("{}")).await;
    let replacement = Mock::start(Script::Json("{}")).await;
    let (unit, first) = Unit::running(&upstream(&original, LONG_DRAIN)).await;
    let [tcp, voice] = unit.targets();
    let pair = get(&voice, "/ready?local", &[BENCH_AUTH]).await.json();
    let prefix = format!("/local/{}", pair["instance"].as_str().unwrap());
    let chat_path = format!("{prefix}{COMPLETIONS}");
    assert_eq!(
        post(&tcp, &chat_path, &[BENCH_AUTH], CHAT).await.status,
        200
    );
    assert_eq!(original.last().path, COMPLETIONS);
    let active = held(&tcp, "in-flight");
    original.await_requests(2).await;
    let config = std::fs::read_to_string(&unit.config).unwrap();
    std::fs::write(
        &unit.config,
        config.replace(&original.upstream, &replacement.upstream),
    )
    .unwrap();
    let second = unit.reload(&first).await;
    // READY precedes the predecessor's stop signal. Wait for the successor to
    // serve while the original process still owns a request.
    await_metric(&voice, PREDECESSORS, 1.0).await;
    assert_eq!(
        post(&tcp, &chat_path, &[BENCH_AUTH], CHAT).await.status,
        404
    );
    assert_eq!(post(&voice, &chat_path, &[], CHAT).await.status, 404);
    assert_eq!(
        get(&voice, &format!("{prefix}/v1/models"), &[])
            .await
            .status,
        404
    );
    assert!(replacement.requests().is_empty());
    assert_eq!(chat(&tcp, &[BENCH_AUTH]).await.status, 200);
    assert_eq!(replacement.requests().len(), 1);
    original.release(1);
    assert_eq!(soon(active).await.unwrap().status, 200);
    first.exited().await;
    second.stop().await;
}

#[tokio::test]
async fn a_reload_hands_the_sockets_to_a_successor_and_refuses_no_request() {
    let mock = Mock::start(Script::sse(events(40), 50)).await;
    let top = "drain_timeout_s = 10\nbackground_drain_s = 0.3";
    let (unit, first) = Unit::running(&upstream(&mock, top)).await;
    // A voice turn and an agent turn in flight, and new requests on both sockets all along.
    let [tcp, unix] = unit.targets();
    let realtime = tokio::spawn(Stream::begin(&unix, &[]).await.finish());
    let background = tokio::spawn(Stream::begin(&tcp, &[AGENTS_AUTH]).await.finish());
    let (stop, stopping) = oneshot::channel();
    let probes = probe(unit.targets(), stopping);
    tokio::time::sleep(Duration::from_millis(100)).await;

    let second = soon(unit.reload(&first)).await;
    let taken_over = Instant::now();
    // The first process drains: the agent turn is cut at its grace, the voice turn finishes whole, and it exits 0.
    let background = soon(background).await.unwrap();
    let relayed = String::from_utf8_lossy(&background.bytes)
        .matches("\"n\":")
        .count();
    background.cut(&events(relayed).concat(), "draining", 503);
    let realtime = soon(realtime).await.unwrap();
    assert!(!realtime.broken);
    assert_eq!(realtime.bytes, events(40).concat());
    first.exited().await;

    // The successor serves on alone, and no request found the sockets closed or got an error.
    tokio::time::sleep(Duration::from_millis(300)).await;
    stop.send(()).unwrap();
    let seen = probes.await.unwrap();
    let failed: Vec<_> = seen.iter().filter(|(_, got)| *got != Ok(200)).collect();
    assert!(failed.is_empty(), "{failed:?}");
    let after = seen.iter().filter(|(sent, _)| *sent > taken_over).count();
    assert!(
        seen.len() > 20 && after > 10,
        "{} probes, {after} after",
        seen.len()
    );
    assert!(unit.socket.exists(), "the sockets stay for the successor");
    second.stop().await;
}

#[tokio::test]
async fn a_reload_whose_successor_cannot_start_changes_nothing() {
    let mock = Mock::start(Script::Json("{}")).await;
    let (unit, gateway) = Unit::running(&upstream(&mock, "")).await;
    std::fs::write(&unit.config, "nonsense = true\n").unwrap();
    gateway.signal(Signal::SIGHUP);
    assert_eq!(unit.notified(2).await, None);
    for target in unit.targets() {
        assert_eq!(models(&target).await, Ok(200));
    }
    gateway.stop().await;
}

#[tokio::test]
async fn a_gateway_that_bound_its_own_sockets_leaves_them_to_its_successor() {
    let mock = Mock::start(Script::Json("{}")).await;
    let (unit, ..) = Unit::new("");
    // Its own TCP port and socket file, as when no socket unit runs it.
    let socket = socket_path();
    let toml = config_toml(ANY_PORT, &socket, &upstream(&mock, ""));
    std::fs::write(&unit.config, toml).unwrap();
    let first = unit.start(None);
    unit.ready().await;
    let second = unit.reload(&first).await;
    first.exited().await;
    // The file the first one bound stays for the successor, which answers on it.
    assert_eq!(models(&Target::Unix(socket.clone())).await, Ok(200));
    second.stop().await;
    let _ = std::fs::remove_file(&socket);
}

/// A background request that the engine holds until released, sent again once when a draining gateway refuses it, as
/// its client is told to.
fn held(target: &Target, tag: &'static str) -> JoinHandle<Reply> {
    let target = target.clone();
    tokio::spawn(async move {
        let headers = [AGENTS_AUTH, (TAG, tag), (GATE, "1")];
        let reply = chat(&target, &headers).await;
        if reply.status == 503 && reply.json()["error"]["code"] == "draining" {
            return chat(&target, &headers).await;
        }
        reply
    })
}

/// Background requests run on into the drain, so that the predecessor holds its two while the successor serves.
const LONG_DRAIN: &str = "drain_timeout_s = 20\nbackground_drain_s = 15";

#[tokio::test]
async fn a_reload_keeps_an_admission_policys_bound_over_both_gateways() {
    let mock = Mock::start(Script::Json("{}")).await;
    let top =
        format!("{LONG_DRAIN}\n[admission]\npolicy = \"static-cap\"\nbackground_max_in_flight = 2");
    let (unit, first) = Unit::running(&upstream(&mock, &top)).await;
    let [tcp, unix] = unit.targets();
    let waiting = waiting("background");
    // The predecessor admits two and holds a third back.
    let mut replies = Vec::new();
    for (n, tag) in [(1, "p1"), (2, "p2")] {
        replies.push(held(&tcp, tag));
        mock.await_requests(n).await;
    }
    let queued = spawn_chat(&tcp, &[AGENTS_AUTH, (TAG, "p3"), (GATE, "1")]);
    await_metric(&unix, &waiting, 1.0).await;

    let second = unit.reload(&first).await;
    // The request waiting at the predecessor is refused, to be sent again: it never reached the engine.
    soon(queued).await.unwrap().refusal(503, "draining");
    // The successor counts the predecessor's two as its own: its requests wait, and go up one for one as those end.
    await_metric(&unix, PREDECESSORS, 2.0).await;
    for (n, tag) in [(1.0, "s1"), (2.0, "s2")] {
        replies.push(held(&tcp, tag));
        await_metric(&unix, &waiting, n).await;
    }
    for n in [2, 3] {
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(mock.tags(), ["p1", "p2", "s1", "s2"][..n]);
        mock.release(1);
        mock.await_requests(n + 1).await;
    }
    mock.release(2);
    all_ok(replies).await;
    // Two gateways, one engine, and never more than the policy's two background requests on it.
    assert_eq!(mock.peak(), 2);
    first.exited().await;
    await_metric(&unix, PREDECESSORS, 0.0).await;
    second.stop().await;
}

#[tokio::test]
async fn a_reload_keeps_the_in_flight_bound_over_both_gateways() {
    let mock = Mock::start(Script::Json("{}")).await;
    let top = format!("max_in_flight = 2\n{LONG_DRAIN}");
    let (unit, first) = Unit::running(&upstream(&mock, &top)).await;
    let [tcp, unix] = unit.targets();
    let mut replies = Vec::new();
    for (n, tag) in [(1, "p1"), (2, "p2")] {
        replies.push(held(&tcp, tag));
        mock.await_requests(n).await;
    }
    let second = unit.reload(&first).await;
    await_metric(&unix, PREDECESSORS, 2.0).await;
    // The predecessor's two fill the bound for both: the successor refuses at once.
    chat(&unix, &[]).await.error(503, "in_flight_limit");
    // One ends, and one fits.
    mock.release(1);
    await_metric(&unix, PREDECESSORS, 1.0).await;
    replies.push(held(&tcp, "s1"));
    mock.await_requests(3).await;
    chat(&unix, &[]).await.error(503, "in_flight_limit");
    mock.release(2);
    all_ok(replies).await;
    assert_eq!(mock.peak(), 2);
    first.exited().await;
    second.stop().await;
}

/// Nodes `a` and `b` behind a gateway process, both healthy: `keys` in both entries, `placement` after [`PLACEMENT`].
async fn two_nodes(keys: &str, placement: &str) -> (TestNode, TestNode, Unit, Process) {
    let a = TestNode::start("a", Script::Json("{}")).await;
    let b = TestNode::start("b", Script::Json("{}")).await;
    let (entry_a, entry_b) = (a.toml(keys), b.toml(keys));
    let top = format!("{LONG_DRAIN}\n{entry_a}{entry_b}{PLACEMENT}{placement}");
    let (unit, gateway) = Unit::running(&top).await;
    for node in ["a", "b"] {
        await_metric(&unit.targets()[1], &node_series("healthy", node), 1.0).await;
    }
    (a, b, unit, gateway)
}

async fn place(target: &Target, call: &str) -> Reply {
    let body = format!(r#"{{"session_id":"{call}","class":"realtime"}}"#);
    post(target, "/v1/sessions", &[], &body).await
}

async fn assert_placed(target: &Target, call: &str, node: &str) {
    let reply = place(target, call).await;
    assert_eq!(reply.status, 200, "{:?}", reply.body);
    assert_eq!(reply.json()["node"], node, "{call}");
}

/// Ends a call by `DELETE /v1/sessions/{id}`.
async fn end(target: &Target, session: &str) {
    let path = format!("/v1/sessions/{session}");
    let reply = call(target, "DELETE", &path, &[], "").await;
    assert_eq!(reply.json()["ended"], true, "{:?}", reply.body);
}

#[tokio::test]
async fn a_reload_keeps_every_sessions_node_and_the_nodes_call_slots() {
    let (a, b, unit, first) = two_nodes(&format!("max_calls = 1\n{UNBOUNDED}"), "").await;
    let [tcp, unix] = unit.targets();
    let agent = async |session| {
        let reply = chat(&tcp, &[AGENTS_AUTH, ("x-session-id", session)]).await;
        assert_eq!(reply.status, 200);
        (a.requests(), b.requests())
    };
    // Placed so that a successor placing them anew would choose otherwise: call-2 on b, call-3 on a where call-1
    // ended, agent-1 on b beside agent-0 on a.
    assert_placed(&unix, "call-1", "a").await;
    assert_placed(&unix, "call-2", "b").await;
    end(&unix, "call-1").await;
    assert_placed(&unix, "call-3", "a").await;
    assert_eq!(agent("agent-0").await, (1, 0));
    assert_eq!(agent("agent-1").await, (1, 1));

    let second = unit.reload(&first).await;
    first.exited().await;
    // Only the successor serves now, and it took every placement over: each call on its node, every call slot
    // taken, each agent's session where its prefix cache is.
    assert_placed(&unix, "call-2", "b").await;
    assert_placed(&unix, "call-3", "a").await;
    place(&unix, "call-4").await.error(503, "no_call_slot");
    assert_eq!(agent("agent-1").await, (1, 2));
    // A placement taken over ends as the successor's own: call-2's end frees its slot on b at once.
    end(&unix, "call-2").await;
    assert_placed(&unix, "call-4", "b").await;
    second.stop().await;
}

/// An idle gateway has no request to wait for, but its successor has yet to read the placements.
#[tokio::test]
async fn a_gateway_that_hands_over_ends_only_once_its_successor_is_told() {
    let mock = Mock::start(Script::Json("{}")).await;
    let bind = async || {
        let config = config(&socket_path(), &upstream(&mock, ""));
        Server::bind(config, Inherited::default()).await.unwrap()
    };
    let (gateway, successor) = (bind().await, bind().await);
    let ledger = gateway.ledger().open(Duration::from_secs(5)).unwrap();
    let ended = tokio::spawn(gateway.run(async { Stopped::HandedOver }));
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!ended.is_finished());
    soon(successor.follow(&ledger)).await.unwrap();
    soon(ended).await.unwrap();
}

/// The predecessor tells its successor of every request that ends, not again of the placements it handed over.
#[tokio::test]
async fn a_placement_that_ends_during_a_reload_stays_ended() {
    let (a, b, unit, first) = two_nodes(&format!("max_calls = 1\n{UNBOUNDED}"), "").await;
    let [tcp, unix] = unit.targets();
    assert_placed(&unix, "call-1", "a").await;
    // Two agents' requests, one on each node, outlast the reload on the predecessor. The second goes to b because the
    // first is in flight on a.
    let one = held(&tcp, "one");
    a.engine.await_requests(1).await;
    let two = held(&tcp, "two");
    b.engine.await_requests(1).await;
    let second = unit.reload(&first).await;
    await_metric(&unix, PREDECESSORS, 2.0).await;
    end(&unix, "call-1").await;
    a.engine.release(1);
    await_metric(&unix, PREDECESSORS, 1.0).await;
    assert_placed(&unix, "call-2", "a").await;
    b.engine.release(1);
    all_ok([one, two]).await;
    first.exited().await;
    second.stop().await;
}

/// The predecessor places a request that is still uploading at the handover after it has handed its placements over.
#[tokio::test]
async fn a_session_whose_first_request_uploads_during_a_reload_keeps_its_node() {
    let (a, b, unit, first) = two_nodes(UNBOUNDED, "").await;
    let [tcp, unix] = unit.targets();
    let agent = async |session| {
        let reply = chat(&tcp, &[AGENTS_AUTH, ("x-session-id", session)]).await;
        assert_eq!(reply.status, 200);
        (a.requests(), b.requests())
    };
    assert_eq!(agent("agent-0").await, (1, 0));
    // The late request's head, and its body once it may go on.
    let (go_on, may_go_on) = std::sync::mpsc::channel::<()>();
    let body = std::iter::once_with(move || {
        let _ = may_go_on.recv();
        CHAT.into()
    });
    let framing = format!("X-Session-Id: late\r\nContent-Length: {}", CHAT.len());
    let late = async { slow_chat(&tcp, AGENTS_KEY, &framing, body).await.0 };
    let reload = async {
        await_metric(&unix, &in_flight("background"), 1.0).await;
        let second = unit.reload(&first).await;
        await_metric(&unix, PREDECESSORS, 1.0).await;
        drop(go_on);
        second
    };
    let (reply, second) = tokio::join!(late, reload);
    assert_eq!(reply.status, 200, "{:?}", reply.body);
    first.exited().await;
    // It ran on b, beside agent-0 on a. Placed anew once agent-0 is gone, it would go to a.
    assert_eq!((a.requests(), b.requests()), (1, 1));
    let gone = call(&tcp, "DELETE", "/v1/sessions/agent-0", &[AGENTS_AUTH], "").await;
    assert_eq!(gone.json()["ended"], true, "{:?}", gone.body);
    assert_eq!(agent("late").await, (1, 2));
    second.stop().await;
}

/// Rather than left to wait until the drain's timeout ends the process.
#[tokio::test]
async fn a_reload_and_a_stop_refuse_a_request_that_a_covering_node_holds_back() {
    for reload in [true, false] {
        let (a, b, unit, first) = two_nodes(UNBOUNDED, "calls = \"fill\"").await;
        let [tcp, unix] = unit.targets();
        // a fails before any call: the call goes to b, the spare, which then covers and holds its agents' requests.
        a.tts.set_healthy(false);
        await_metric(&unix, &node_series("healthy", "a"), 0.0).await;
        assert_placed(&unix, "call-1", "b").await;
        await_metric(&unix, &node_series("covering", "b"), 1.0).await;
        // An interactive request, which the drain's cut never ends.
        let waiting = spawn_chat(&tcp, &[AGENTS_AUTH, INTERACTIVE]);
        await_metric(&unix, &node_series("failover_waiting", "b"), 1.0).await;
        let second = if reload {
            Some(unit.reload(&first).await)
        } else {
            first.signal(Signal::SIGTERM);
            None
        };
        let message = soon(waiting).await.unwrap().refusal(503, "draining");
        assert_eq!(message.contains("stopping"), !reload, "{message}");
        assert_eq!(b.requests(), 0);
        first.exited().await;
        if let Some(second) = second {
            second.stop().await;
        }
    }
}

#[tokio::test]
async fn a_stop_records_a_stream_it_cuts_at_the_drain_timeout_as_drained() {
    let mock = Mock::start(Script::sse(events(200), 50)).await;
    let top = "log_format = \"json\"\ndrain_timeout_s = 0.5\nbackground_drain_s = 0.3";
    let (unit, gateway) = Unit::running(&upstream(&mock, top)).await;
    // A voice turn, which the drain's cut never ends: only the drain's timeout, when the process exits under it.
    let turn = Stream::begin(&unit.targets()[1], &[]).await;
    gateway.signal(Signal::SIGTERM);
    let ended = soon(turn.finish()).await;
    assert!(ended.broken, "the stream breaks off without its end");
    gateway.exited().await;
    // Its record says that the drain cut it, not that it completed.
    let log = std::fs::read_to_string(&unit.log).unwrap();
    let records: Vec<serde_json::Value> = log
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .filter(|line: &serde_json::Value| line["target"] == "flatshare_gateway::request")
        .collect();
    let [record] = &records[..] else {
        panic!("one request's record: {log}")
    };
    assert_eq!(record["route"], COMPLETIONS, "{record}");
    assert_eq!(record["status"], 200, "{record}");
    assert_eq!(record["outcome"], "drained", "{record}");
}
