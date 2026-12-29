# Python packages

Each package has its own `pyproject.toml` and `uv.lock`. `make test-vllm` tests the scheduler's package and
`make test-python` the others.

| Package | What it is |
|---|---|
| [`flatshare_talk`](flatshare_talk/README.md) | The talk with a coding agent, on a Mac |
| [`flatshare_vllm`](flatshare_vllm/README.md) | The scheduler for vLLM, its build and its probes |
| [`flatshare_voice`](flatshare_voice/README.md) | The voice worker for calls, and the callers that measure it |
| [`flatshare_bench`](flatshare_bench/README.md) | The evaluation, its records, figures and tables |
| [`flatshare_stats`](flatshare_stats/README.md) | The statistics that the others publish |

The tests of `flatshare_bench` also cover what has no package of its own: the deployment's scripts, the alert rules, the
records' tables, and the documents' links and numbers.
