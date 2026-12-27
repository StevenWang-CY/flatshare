# Rust crates

One Cargo workspace. `make lint-rust` and `make test-rust` check it.

| Crate | What it is |
|---|---|
| [`flatshare-gateway`](flatshare-gateway/README.md) | The gateway in front of the engines |
| [`flatshare-sim`](flatshare-sim/README.md) | The simulator of the engine's scheduler and caches |
| [`flatshare-core`](flatshare-core/README.md) | The step model, the cache's geometry and the admission policies they share |
| [`flatshare-proto`](flatshare-proto/README.md) | The wire types |
