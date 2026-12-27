# Contributing to Flatshare

Contributions are under the project's [Apache-2.0](LICENSE) licence, and everyone taking part follows the
[code of conduct](CODE_OF_CONDUCT.md).

## Build and test

You need Rust 1.98, which `rust-toolchain.toml` pins, [uv](https://docs.astral.sh/uv/), Python 3.12, git and GNU Make
3.81 or newer. Nothing here needs a GPU. `make help` lists every target.

| Command | What it does |
|---|---|
| `make check` | Every lint and unit test. The first run fetches vLLM's source into `~/.cache/flatshare` |
| `make fmt` | Formats the code |
| `make test-make-room-ci` | Runs vLLM's own scheduler on a CPU with Flatshare's patches: its behavior with each part on, and its schedules against the pull requests'. Linux x86-64, for vLLM 0.32.0, and 0.33.0 with `VLLM_REF=v0.33.0` |
| `make test-make-room TORCH_PYTHON=PY`, `make test-trace TORCH_PYTHON=PY` | The same with a Python of your own, by its absolute path: CPU torch 2.13 for vLLM 0.32.0, or 2.14 for 0.33.0 |
| `make figures`, `make tables` | Draw the documents' figures and print their tables from the records |
| `make schema`, `make metrics`, `make profiles UPDATE=1` | Write the files that tests hold to their source |

CI runs `make check`, and `make test-make-room-ci` for both vLLM versions, on Ubuntu. It also checks the install plans of
the portable node for CUDA, ROCm and Intel, and loads the scheduler and the speech service on macOS. It has no GPU: the
[portable guide](deploy/portable/README.md#qualify-a-deployment) says how to check one, and the
[runbook](ops/RUNBOOK.md) how to deploy the reference hosts. The tests marked `integration` need a LiveKit server on
Linux.

## Changes

- **The scheduler's rules** are proposed to vLLM in [#65282](https://github.com/vllm-project/vllm/pull/65282) and
  [#65283](https://github.com/vllm-project/vllm/pull/65283), and the patches here follow those branches
  ([how](python/flatshare_vllm/README.md#one-source-for-the-change)). A change to a rule belongs there, or in an issue
  here first.
- **A measurement** gets a directory of its own under [`benchmarks/results`](benchmarks/results/README.md), with a
  README that says what ran and how to compute its tables again. It does not change once it is in a release.
- **A number in a document** comes from a record, a test or a script, and says which.

## Versions

Releases are numbered vMAJOR.MINOR. A release may change configuration keys, what is refused and the names of
outcomes. [CHANGELOG.md](CHANGELOG.md) lists each such change with what to do about it. A key that was renamed is
refused at the start with the name that replaces it, so an old configuration never runs with a default in its place.

## Commits and pull requests

- One logical change a commit. Start the subject with the area and an imperative verb, as in
  `[Gateway] Preserve Unix listener ownership across restarts`, and say in the body why the change matters.
- Sign off each commit (`git commit -s`), which certifies the
  [Developer Certificate of Origin](https://developercertificate.org/).
- Open the pull request against `main`. Say what changes for a user, which checks you ran and what they gave.
- Leave out tool credits, generated-by footers and links to editing sessions.

## Questions

Ask in an [issue](https://github.com/StevenWang-CY/flatshare/issues/new/choose). Report a vulnerability privately, as
[SECURITY.md](SECURITY.md) describes.
