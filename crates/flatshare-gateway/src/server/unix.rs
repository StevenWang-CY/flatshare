//! Pathname ownership for listeners that the gateway binds itself.

use std::fs::{self, File, Metadata, Permissions};
use std::io;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::UnixListener as StdListener;
use std::path::{Path, PathBuf};

use socket2::{Domain, SockAddr, Socket, Type};
use tokio::net::UnixListener;

use super::context;

#[derive(Debug, PartialEq, Eq)]
struct Identity {
    device: u64,
    inode: u64,
    // A stale socket may release its inode before the previous gateway finishes draining.
    changed: (i64, i64),
}

impl From<Metadata> for Identity {
    fn from(meta: Metadata) -> Self {
        Self {
            device: meta.dev(),
            inode: meta.ino(),
            changed: (meta.ctime(), meta.ctime_nsec()),
        }
    }
}

#[derive(Debug)]
pub(super) struct SocketFile {
    path: PathBuf,
    identity: Option<Identity>,
}

impl SocketFile {
    /// The successor inherited this listener.
    pub(super) fn keep(mut self) {
        self.identity = None;
    }

    fn remove(&self, owned: &Identity) -> io::Result<()> {
        let _directory = lock_directory(&self.path)?;
        let current = fs::symlink_metadata(&self.path)?;
        if Identity::from(current) == *owned {
            fs::remove_file(&self.path)?;
        }
        Ok(())
    }
}

impl Drop for SocketFile {
    fn drop(&mut self) {
        if let Some(owned) = &self.identity
            && let Err(err) = self.remove(owned)
            && err.kind() != io::ErrorKind::NotFound
        {
            tracing::warn!(path = %self.path.display(), error = %err, "cannot remove the socket file");
        }
    }
}

pub(super) async fn bind_unix(path: &Path) -> io::Result<(UnixListener, SocketFile)> {
    let path = path.to_owned();
    let (listener, file) = tokio::task::spawn_blocking(move || {
        let _directory = lock_directory(&path)?;
        bind_locked(&path).map_err(|err| context(err, path.display()))
    })
    .await??;
    Ok((UnixListener::from_std(listener)?, file))
}

fn bind_locked(path: &Path) -> io::Result<(StdListener, SocketFile)> {
    let listener = match StdListener::bind(path) {
        Err(busy) if busy.kind() == io::ErrorKind::AddrInUse => {
            if !fs::symlink_metadata(path)?.file_type().is_socket() {
                return Err(busy);
            }
            // A full accept queue and a different socket type both have live owners.
            // Only a refused connection identifies a socket left behind by a dead process.
            let probe = Socket::new(Domain::UNIX, Type::STREAM, None)?;
            probe.set_nonblocking(true)?;
            match probe.connect(&SockAddr::unix(path)?) {
                Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => {
                    fs::remove_file(path)?;
                    StdListener::bind(path)?
                }
                _ => return Err(busy),
            }
        }
        result => result?,
    };
    let setup = || {
        listener.set_nonblocking(true)?;
        fs::set_permissions(path, Permissions::from_mode(0o600))?;
        fs::symlink_metadata(path)
    };
    match setup() {
        Ok(meta) => Ok((
            listener,
            SocketFile {
                path: path.to_owned(),
                identity: Some(meta.into()),
            },
        )),
        Err(err) => {
            fs::remove_file(path)?;
            Err(err)
        }
    }
}

/// Serialize bind, stale-file recovery and unlink across gateways sharing a runtime directory.
/// The directory also protects a new socket between bind and chmod.
fn lock_directory(path: &Path) -> io::Result<File> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let directory = File::open(dir).map_err(|err| context(err, dir.display()))?;
    let meta = directory.metadata()?;
    if meta.uid() != nix::unistd::Uid::effective().as_raw() || meta.mode() & 0o077 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "{}: the socket's directory must belong to the gateway's user alone (mode 700); {} is mode {:o}, owned by uid {}",
                path.display(),
                dir.display(),
                meta.mode() & 0o7777,
                meta.uid()
            ),
        ));
    }
    directory
        .lock()
        .map_err(|err| context(err, dir.display()))?;
    Ok(directory)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_socket_is_bound_only_in_a_directory_that_others_cannot_enter() {
        let dir = std::env::temp_dir().join(format!("flatshare-gw-dir-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("gw.sock");
        let user = nix::unistd::Uid::effective();
        for mode in [0o755, 0o750, 0o711, 0o701] {
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(mode)).unwrap();
            let err = bind_unix(&path).await.unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
            let says = format!("{} is mode {mode:o}, owned by uid {user}", dir.display());
            assert!(err.to_string().ends_with(&says), "{err}");
            assert!(!path.exists(), "refused before binding");
        }
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let (listener, file) = bind_unix(&path).await.unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        drop((listener, file));
        assert!(!path.exists(), "removed with the server's socket file");
        std::fs::remove_dir(&dir).unwrap();
    }
}
