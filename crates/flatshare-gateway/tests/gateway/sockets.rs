//! The listeners: a Unix socket the gateway binds (private, a stale one replaced, a live one never), and the sockets it
//! inherits, as systemd's socket activation passes them, so that they outlive any one gateway process.

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixDatagram, UnixListener};
use std::path::Path;
use std::time::Duration;

use flatshare_gateway::{Config, Inherited, Server};

use crate::common::*;

/// The configuration of a gateway of `mock` whose Unix socket is at `path`.
fn at(path: &Path, mock: &Mock) -> Config {
    config(path, &format!("upstream = \"{}\"", mock.upstream))
}

#[tokio::test]
async fn the_unix_listener_replaces_a_stale_socket_is_private_and_cleans_up() {
    let mock = Mock::start(Script::Json("{}")).await;
    let path = socket_path();
    // A socket file left behind by a process that died: of two starts, one takes it over.
    drop(UnixListener::bind(&path).unwrap());
    let config = at(&path, &mock);
    let starts = tokio::join!(
        Server::bind(config.clone(), Inherited::default()),
        Server::bind(config.clone(), Inherited::default()),
    );
    let (server, error) = match starts {
        (Ok(server), Err(error)) | (Err(error), Ok(server)) => (server, error),
        both => panic!("expected one owner: {both:?}"),
    };
    assert_eq!(error.kind(), ErrorKind::AddrInUse);
    let mode = std::fs::metadata(&path).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
    drop(server);
    assert!(!path.exists(), "the socket file is removed at exit");

    // A server whose socket another replaced leaves the other's.
    let old = Server::bind(config.clone(), Inherited::default())
        .await
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    let next = Gateway::run(config, Inherited::default()).await;
    drop(old);
    assert_eq!(chat(&next.unix, &[]).await.status, 200);
    assert_eq!(mock.last().header("x-vllm-priority"), Some("0"));
    next.stopped().await;
    assert!(!path.exists());
}

#[tokio::test]
async fn a_path_that_is_not_a_stale_socket_is_left_alone() {
    let mock = Mock::start(Script::Json("{}")).await;
    let (file, live) = (socket_path(), socket_path());
    std::fs::write(&file, "not a socket").unwrap();
    let datagram = UnixDatagram::bind(&live).unwrap();
    for path in [&file, &live] {
        let bound = Server::bind(at(path, &mock), Inherited::default()).await;
        assert!(bound.is_err());
    }
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "not a socket");
    let client = UnixDatagram::unbound().unwrap();
    client.send_to(b"x", &live).unwrap();
    assert_eq!(datagram.recv(&mut [0; 1]).unwrap(), 1);
    for path in [&file, &live] {
        std::fs::remove_file(path).unwrap();
    }
}

/// Connects to `addr` now and sends a chat completion, before any gateway accepts there; the thread gives the answer.
pub fn early_client(addr: SocketAddr) -> std::thread::JoinHandle<String> {
    let mut stream = TcpStream::connect(addr).expect("a listening socket queues the connection");
    let length = CHAT.len();
    let request = format!(
        "POST {COMPLETIONS} HTTP/1.1\r\nHost: gateway\r\nAuthorization: Bearer {AGENTS_KEY}\r\n\
         Content-Type: application/json\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n{CHAT}",
    );
    stream.write_all(request.as_bytes()).unwrap();
    std::thread::spawn(move || {
        let timeout = Some(Duration::from_secs(30));
        stream.set_read_timeout(timeout).unwrap();
        let mut answer = String::new();
        stream.read_to_string(&mut answer).unwrap();
        answer
    })
}

#[tokio::test]
async fn inherited_sockets_serve_the_connections_made_before_and_stay_after_the_stop() {
    let mock = Mock::start(Script::Json("{}")).await;
    let tcp = TcpListener::bind(ANY_PORT).unwrap();
    let addr = tcp.local_addr().unwrap();
    let path = socket_path();
    let unix = UnixListener::bind(&path).unwrap();
    let early = early_client(addr);
    let toml = config_toml(
        &addr.to_string(),
        &path,
        &format!("upstream = \"{}\"", mock.upstream),
    );
    let inherited = Inherited::default().tcp(tcp).unix(unix);
    let gw = Gateway::run(Config::from_toml(&toml).unwrap(), inherited).await;
    let answer = tokio::task::spawn_blocking(|| early.join().unwrap());
    let answer = answer.await.unwrap();
    assert!(answer.starts_with("HTTP/1.1 200 OK\r\n"), "{answer}");
    assert_eq!(chat(&gw.unix, &[]).await.status, 200);
    gw.stopped().await;
    assert!(
        path.exists(),
        "an inherited socket's file is its owner's to remove"
    );
    std::fs::remove_file(&path).unwrap();
}

#[tokio::test]
async fn a_listener_without_an_inherited_socket_is_bound_and_an_unnamed_socket_is_refused() {
    let mock = Mock::start(Script::Json("{}")).await;
    let path = socket_path();
    let unix = UnixListener::bind(&path).unwrap();
    // The TCP listener is the gateway's own; the Unix one is inherited.
    let config = at(&path, &mock);
    let gw = Gateway::run(config.clone(), Inherited::default().unix(unix)).await;
    for target in [&gw.tcp, &gw.unix] {
        assert_eq!(get(target, "/health", &[]).await.status, 200);
    }
    gw.stopped().await;

    // A socket at a path no entry names.
    let stray_path = socket_path();
    let stray = UnixListener::bind(&stray_path).unwrap();
    let bound = Server::bind(config, Inherited::default().unix(stray)).await;
    let error = bound.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    let stray = format!(
        "that no [[listen]] entry names, so that nothing would accept on them: unix {}",
        stray_path.display()
    );
    assert!(error.to_string().contains(&stray), "{error}");
    // The refused start bound nothing: the socket file the first gateway left is as it was.
    assert!(path.exists());
    for file in [&path, &stray_path] {
        std::fs::remove_file(file).unwrap();
    }
}
