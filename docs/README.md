# Documentation

| To | Read |
|---|---|
| Understand what Flatshare does, and how well | The [report](REPORT.md) |
| Follow a request through the system and find its code | [Architecture](ARCHITECTURE.md) |
| See why it is built this way | [Decisions](DECISIONS.md) |
| Look up a number and the run it comes from | [Benchmarks](BENCHMARKS.md) |
| Run it beside your own calls | [Production](PRODUCTION.md), and the [portable node](../deploy/portable/README.md) to try it on one machine |
| Set it up for another GPU | [Hardware](HARDWARE.md) |
| Connect a client | [Protocol](PROTOCOL.md) |
| Deploy, watch and repair a running service | [Runbook](../ops/RUNBOOK.md), with its [alerts and dashboard](../ops/README.md) |
| Measure something again | [Benchmark harness](../benchmarks/README.md) |

## Components

| Component | What it is |
|---|---|
| [`flatshare_vllm`](../python/flatshare_vllm/README.md) | The scheduler for vLLM, its build and its probes |
| [`flatshare-gateway`](../crates/flatshare-gateway/README.md) | The gateway: classes, bounds, placement and failover |
| [`flatshare_voice`](../python/flatshare_voice/README.md) | The voice worker, and the scripted callers that measure it |
| [`flatshare_bench`](../python/flatshare_bench/README.md) | The evaluation: replay, records, figures and tables |
| [`flatshare-sim`](../crates/flatshare-sim/README.md) | The simulator of the engine's scheduler and caches |
| [`flatshare-core`](../crates/flatshare-core/README.md), [`flatshare-proto`](../crates/flatshare-proto/README.md), [`flatshare_stats`](../python/flatshare_stats/README.md) | Cost models and policies, wire types, and statistics that the others share |
| [`deploy`](../deploy/README.md) | The hosts' files, the hardware profiles and the release tool |

[Contributing](../CONTRIBUTING.md) · [Release notes](../CHANGELOG.md) · [Security](../SECURITY.md) ·
[Third-party software and models](../THIRD-PARTY.md) · [Logo](brand/README.md)
