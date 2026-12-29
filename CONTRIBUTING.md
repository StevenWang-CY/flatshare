# Contributing to Flatshare

Contributions are under the project's [Apache-2.0](LICENSE) licence, and everyone taking part follows the
[code of conduct](CODE_OF_CONDUCT.md).

## Build and test

You need Rust 1.98, which `rust-toolchain.toml` pins, [uv](https://docs.astral.sh/uv/), Python 3.12, Node 22 for the
talk's page, git and GNU Make 3.81 or newer. Nothing here needs a GPU. `make help` lists every target.

| Command | What it does |
|---|---|
| `make check` | Every lint and unit test |
| `make fmt` | Formats the code |
| `make test-make-room-ci` | Runs vLLM's own scheduler with Flatshare's patches on a CPU, on Linux x86-64 |
| `make test-make-room` | The same with a Python of your own: the behavior of each part |
| `make test-trace` | And its schedules, step for step against the first two patches alone |
| `make figures`, `make tables` | Draw the documents' figures and print their tables from the records |
| `make schema`, `make metrics` | Write the events' schema and the metrics' lists, which tests hold to the code |
| `make profiles UPDATE=1` | Writes the hosts' files from their profiles, which a test compares |

The first `make check` fetches vLLM's source into `~/.cache/flatshare`. The scheduler's tests run on vLLM 0.32.0, and
with `VLLM_REF=v0.33.0` or `VLLM_REF=v0.36.0` on those releases. `TORCH_PYTHON` is the absolute path of a Python of your
own, with CPU torch 2.13 for vLLM 0.32.0 or 2.14 for the other two.

CI runs `make check`, and `make test-make-room-ci` for vLLM 0.32.0 and 0.33.0, on Ubuntu. It also checks the install
plans of the portable node for CUDA, ROCm and Intel, and loads the scheduler and the speech service on macOS. It has no
GPU: the [portable guide](deploy/portable/README.md#compare-two-settings) says how to check one, and the
[runbook](ops/RUNBOOK.md) how to deploy the reference hosts. The tests marked `integration` need a LiveKit server on
Linux.

A change to the talk needs a [rehearsal](python/flatshare_talk/README.md#rehearse) too, on a Mac: only there do the real
voice model and the real Claude Code meet.

## Changes

- **The scheduler's rules** are proposed to vLLM in [#65282](https://github.com/vllm-project/vllm/pull/65282) and
  [#65283](https://github.com/vllm-project/vllm/pull/65283), and the patches here are their revision of 9 November
  2026. A change to a rule starts with an issue here, in the form "Question". It is made on
  [the fork's branches](python/flatshare_vllm/README.md#one-source-for-the-change) of vLLM 0.32.0, 0.33.0 and 0.36.0,
  from which the patches are written.
- **A measurement** gets a directory of its own under [`benchmarks/results`](benchmarks/results/README.md), with a
  README that says what ran and how to compute its tables again. It does not change once it is in a release.
- **A number in a document** comes from a record, a test or a script, and says which.

## Versions

Releases are numbered vMAJOR.MINOR. A release may change configuration keys, what is refused and the names of outcomes.
[CHANGELOG.md](CHANGELOG.md) lists each such change with what to do about it. A key that is gone is refused at the
start, so an old configuration never runs with a default in its place.

## Commits and pull requests

- One logical change a commit. Start the subject with the area and an imperative verb, as in `[Gateway] Preserve Unix
  listener ownership across restarts`, and say in the body why the change matters.
- Sign off each commit (`git commit -s`), which certifies the
  [Developer Certificate of Origin](https://developercertificate.org/).
- Open the pull request against `main`. Say what changes for a user, which checks you ran and what they gave.
- Leave out tool credits, generated-by footers and links to editing sessions.

## Questions

Ask in an [issue](https://github.com/StevenWang-CY/flatshare/issues/new/choose). Report a vulnerability privately, as
[SECURITY.md](SECURITY.md) describes.
