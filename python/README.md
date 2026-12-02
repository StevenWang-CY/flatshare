# Python packages

Each package has its own `pyproject.toml` and `uv.lock`. Run `make test-vllm` for the scheduler package
and `make test-python` for the other three.

| Package | What it is | Depends on |
|---|---|---|
| [`flatshare_vllm`](flatshare_vllm/README.md) | Builds the scheduler from patched vLLM source and measures it under load | The builder uses Python's standard library. The `probes` extra installs aiohttp and `flatshare_stats` for the HTTP clients. |
| [`flatshare_voice`](flatshare_voice/README.md) | The voice worker on LiveKit Agents, and the callers that measure voice-to-voice latency from waveforms | LiveKit Agents 1.8.8 with its SDK, the OpenAI client, `flatshare_stats` |
| [`flatshare_bench`](flatshare_bench/README.md) | The measurement tools: the trace replay, E2's harness and report, the soak, the drills' client, and the code that draws every figure | `flatshare_stats`, aiohttp, httpx, orjson and fonttools; AIPerf 0.13.0 as the `aiperf` extra |
| [`flatshare_stats`](flatshare_stats/README.md) | The statistics the records publish, each defined once | The standard library only |

`flatshare_bench`'s tests also hold the rest of the repository in step: the deployment's scripts and units, the alert
rules, the committed records' tables, and the documents' links, numbers and prose.
[ARCHITECTURE.md](../docs/ARCHITECTURE.md#at-a-glance) places each package in the system.
