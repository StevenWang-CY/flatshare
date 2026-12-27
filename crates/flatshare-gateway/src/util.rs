//! Helpers that no layer of the gateway owns.

use std::sync::Weak;
use std::time::{Duration, Instant};

/// Lowercase hexadecimal.
pub(crate) fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    bytes
        .iter()
        .flat_map(|b| [DIGITS[usize::from(b >> 4)], DIGITS[usize::from(b & 15)]])
        .map(char::from)
        .collect()
}

/// 128 random bits as 32 hex digits, from the operating system's generator.
pub(crate) fn random_hex() -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("the operating system's random number generator failed");
    hex(&bytes)
}

/// Calls `expire` on `what` when it last said that the next expiry is due, until `what` is gone. Everything expires
/// `within` after it began, so nothing that begins while this sleeps can expire before it wakes.
pub(crate) async fn expire<T>(
    what: Weak<T>,
    within: Duration,
    expire: impl Fn(&T, Instant) -> Option<Instant>,
) {
    let mut next = Instant::now() + within;
    loop {
        tokio::time::sleep_until(next.into()).await;
        let Some(what) = what.upgrade() else {
            return;
        };
        let now = Instant::now();
        next = expire(&what, now).unwrap_or(now + within);
    }
}

/// Compares `text` with the crate's checked-in `file`, which `make {command}` writes anew by setting `variable`.
#[cfg(test)]
pub(crate) fn assert_checked_in(file: &str, text: &str, variable: &str, command: &str) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
    if std::env::var_os(variable).is_some() {
        std::fs::write(&path, text).unwrap();
    }
    assert!(
        std::fs::read_to_string(&path).unwrap_or_default() == text,
        "{} is stale; write it anew with `make {command}`",
        path.display()
    );
}
