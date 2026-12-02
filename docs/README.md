# Documentation

Flatshare gives voice and coding requests different priorities on a shared GPU. For latency and throughput on
the RTX 5060 Ti, see the [project overview](../README.md).

## Start here

- Follow a request from the voice worker through the gateway to vLLM's scheduler. [Architecture](ARCHITECTURE.md)
- Read the experiments that led to KV preemption and the realtime reply window. [Research report](REPORT.md)
- Look up a measure, a workload or the name used in a record. [Glossary](GLOSSARY.md)
- Compare the design with other schedulers, routers and serving systems. [Prior art](PRIOR-ART.md)

## Deploy and operate

| Task | Guide |
|---|---|
| Choose a GPU and check the evidence for its runtime | [Hardware support](HARDWARE.md) |
| Install a single node, connect speech and qualify it under load | [Portable deployment](../deploy/portable/README.md) |
| Reproduce the measured RTX 5060 Ti service | [Reference deployment](PRODUCTION.md) · [Host configurations](../deploy/README.md) · [Engine container](../deploy/container/README.md) |
| Set service objectives or integrate a client | [Service classes and SLOs](SLO.md) · [Gateway protocol](PROTOCOL.md) |
| Upgrade, monitor or recover a running service | [Runbook](../ops/RUNBOOK.md) · [Drills, alerts and dashboard](../ops/README.md) |

## The evidence

| Question | Evidence |
|---|---|
| Where did a published number come from? | [Benchmark results](BENCHMARKS.md) · [Raw records by study](../benchmarks/results/README.md) · [Code revisions](REVISIONS.md) |
| How can I rerun an experiment? | [Experiment design](EXPERIMENTS.md) · [Benchmark tools](../benchmarks/README.md) · [E2 campaigns](../benchmarks/e2/README.md) |
| Which conclusions carry to other hardware? | [M5 Max and MLX](../benchmarks/results/2026-12-02-mlx/README.md) · [A100 results](BENCHMARKS.md#do-the-rules-carry-to-a-datacenter-card) · [A100 rehearsal](../benchmarks/a100/rehearsal/README.md) |
| Can the agents do useful work, and how many can the service sustain? | [Model quality](../benchmarks/quality/GATE.md) · [Capacity and placement](../benchmarks/quality/RESOURCE-GATE.md) |
| What limited the FP8 KV cache on the reference node? | [Failure record](../benchmarks/fp8/README.md) |

## Decisions

| Area | Decision records |
|---|---|
| Control plane | [Initial gateway design](adr/0001-control-plane-in-front-of-stock-vllm.md) · [Serving gateway](adr/0007-the-gateway-is-the-serving-control-plane.md) |
| Service classes | [Shared lifecycle events](adr/0002-one-lifecycle-event-schema.md) · [Realtime admission](adr/0003-realtime-is-never-shed.md) · [Realtime scheduling in the engine](adr/0006-the-engine-change-carries-the-realtime-tier.md) |
| Memory and placement | [Native CPU offload](adr/0004-native-cpu-offload-tier.md) · [Private services and node-local KV](adr/0005-loopback-services-and-node-sticky-kv.md) · [Two cards and a warm spare](adr/0008-two-cards-consolidation-with-a-warm-spare.md) |
| Releases | [Immutable releases and serving profiles](adr/0009-immutable-releases-and-the-exact-serving-profile.md) |

## Components

| Area | Implementation |
|---|---|
| Serving | [Gateway](../crates/flatshare-gateway/README.md) · [Wire types](../crates/flatshare-proto/README.md) · [vLLM scheduler and probes](../python/flatshare_vllm/README.md) · [Voice worker and callers](../python/flatshare_voice/README.md) |
| Modeling | [Admission policies and cost models](../crates/flatshare-core/README.md) · [KV simulator](../crates/flatshare-sim/README.md) |
| Evaluation | [Replay and reporting](../python/flatshare_bench/README.md) · [Statistics](../python/flatshare_stats/README.md) · [Engine variants](../deploy/phastform/variants/README.md) |

Package dependencies are listed in the [Rust workspace](../crates/README.md) and [Python package guide](../python/README.md).

## The project

[Contributing](../CONTRIBUTING.md) · [Release notes](../CHANGELOG.md) · [Security reports](../SECURITY.md) ·
[Third-party software and models](../THIRD-PARTY.md) · [Brand assets](brand/README.md)
