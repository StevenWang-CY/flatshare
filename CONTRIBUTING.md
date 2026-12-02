# Contributing to Flatshare

How to build and test the repository, what a change needs before review, what a release may change, and where
questions go. Contributions are under the project's [Apache-2.0](LICENSE) licence, and everyone taking part follows the
[code of conduct](CODE_OF_CONDUCT.md).

## Build and test

You need Rust 1.98 (`rust-toolchain.toml` pins it), [uv](https://docs.astral.sh/uv/), Python 3.12, git and GNU Make
3.81 or newer. CI runs Ubuntu 24.04's 4.3, and the 3.81 that macOS ships reads the Makefile too. Nothing CI runs needs a
GPU.

CI checks the probe commands from installed wheels, runs the CPU scheduler suites on vLLM 0.32.0 and 0.33.0,
and resolves four native x86-64 install plans on Ubuntu. On macOS 15, the oldest release supported by the Metal
wheel, CI installs both arm64 runtime locks. It loads the scheduler named in the engine profile and imports the
speech service with model downloads disabled. For checks on a physical GPU, follow the
[portable guide](deploy/portable/README.md#qualify-a-deployment).

| Command | What it runs | What it needs |
|---|---|---|
| `make check` | Rust and Python lint and unit tests (note 1) | The network on first use, to make a sparse vLLM checkout in `~/.cache/flatshare` |
| `make fmt` | rustfmt and ruff's fixes | — |
| `make test-make-room-ci` | The make-room variant's behavior suite and its trace against the pull requests' own patches, on vLLM's real scheduler with CPU torch: CI's `make-room` job on 0.32.0 and 0.33.0 | Linux x86-64, for the environment `python/flatshare_vllm/requirements-cpu.txt` pins (uv builds it in `build/cpu-env`) |
| `make test-make-room TORCH_PYTHON=PY`, `make test-trace TORCH_PYTHON=PY` | The same two suites with an interpreter of your own | An absolute interpreter path with CPU torch and the dependencies for `VLLM_REF`. Use torch 2.13 for v0.32.0 or 2.14 for v0.33.0 |
| `make perf-make-room TORCH_PYTHON=PY` | The change's cost per scheduler step against the tracked baseline, measured on peacock | The same interpreter; on another machine, measure its own baseline first ([how](python/flatshare_vllm/README.md#upkeep-the-changes-cost-and-its-fit-upstream)) |
| `make compat-upstream` | Whether #65282 and #65283 still merge into vLLM's main, and how make-room's patches fit vLLM's newest release, hunk by hunk (note 2) | The network and git 2.38 or newer |
| `make schema`, `make metrics` | Regenerate the wire types' JSON Schemas and the gateway's metrics exposition; a test fails until a changed type or metric is regenerated | — |
| `make reproduce-e2`, `make reproduce-e2-w5`, `make reproduce-e2-a100` | Rebuild E2's reports from the committed records | — |
| `make figures` | Regenerate the documents' figures, the charts from the records and the diagrams from their code | — |

1. `make lint` runs rustfmt, clippy with warnings as errors, and ruff's check and format. `make test` runs every Rust
   test, the engine variants' build tests against vLLM v0.32.0's source, and each Python package's unit tests.
2. It also checks whether make-room's backport is still the pull requests' heads but for the adaptations its patches'
   headers name.

What CI does not run:

- **A GPU node with the deployment**, for the probes, E0, E2 points and the failure drills.
  [ops/RUNBOOK.md](ops/RUNBOOK.md) deploys the box's hosts, and [docs/HARDWARE.md](docs/HARDWARE.md) another GPU or a
  single host.
- **The integration tests** (`pytest -m integration`), which need a LiveKit server on Linux with unprivileged user
  namespaces, or fetch their own dependencies.
- **The corpus** of 32× agent traces, which `make reproduce-e1 CORPUS=DIR` and `make forecast-a100 CORPUS=DIR` need.
  It stays outside the repository ([how to make it](python/flatshare_bench/README.md#quick-start-cyan)).

## Changes

- **The change.** Its source is the two pull requests proposed to vLLM, #65282 and #65283; make-room's patches are
  rewritten from their branches ([one source](python/flatshare_vllm/README.md#one-source-for-the-change)). A change to
  the rules belongs on those pull requests, or in an issue here first.
- **Records.** A record in `benchmarks/results` is frozen once a release carries it, and is still being written until
  then. A new measurement gets a dated directory of its own, with a README that says what ran, on which revision, and
  the command that recomputes its tables. After release only two parts of a record change: its `report/`, which that
  command rewrites when the report's code changes, and its `figure.toml`, which names the points a figure draws, with
  that figure.
- **Documents.** A number comes from a record, a test or a script, and says which. A term is the one
  [the glossary](docs/GLOSSARY.md) gives, and [docs/README.md](docs/README.md) says which document a fact belongs in.

## Versions and compatibility

Releases are numbered vMAJOR.MINOR, and every package of a release carries its version, such as 1.17.0 at v1.17.

- **What a minor release may change.** What an operator configures and reads: configuration keys, what is refused,
  and outcome names. In v1.6, for one, the gateway began to refuse a request whose `n` exceeds `max_choices`, and the
  outcome `error` became `transport_error`.
- **Where each change is listed.** In [CHANGELOG.md](CHANGELOG.md), under "Upgrading from" the release before it, with
  what to change in a configuration or a client that relied on the old behavior.
- **How a renamed key is refused.** Its old name is refused at start, as an unknown key is, and the message names the
  key that replaces it, such as `headers_timeout_s` for `first_byte_timeout_s`. The gateway exits 2 with the file and
  the cause, so a configuration written for the release before never runs with a default in the renamed key's place.

## Commits and pull requests

- Keep one logical change per commit. Start the subject with the affected area and an imperative verb, as in
  `[Gateway] Preserve Unix listener ownership across restarts`. Use the body to explain why the change matters
  and wrap it at about 100 columns.
- Sign off every commit (`git commit -s`). The `Signed-off-by` line certifies the
  [Developer Certificate of Origin 1.1](https://developercertificate.org/) for the change.
- Give the pull request a title that names the change. Describe its effect and report the checks you ran and
  their results. Open it against `main`. CI's jobs must pass.
- Omit tool credits, generated-by footers and editing-session links from commit messages and pull requests.

## Questions

Ask in an [issue](https://github.com/StevenWang-CY/flatshare/issues/new/choose) with the question form. Report a
vulnerability privately instead, as [SECURITY.md](SECURITY.md) describes.
