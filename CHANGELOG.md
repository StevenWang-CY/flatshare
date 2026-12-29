# Changelog

Newest first. Each version links to its release, which has its full notes and files.

## [v3.1](https://github.com/StevenWang-CY/flatshare/releases/tag/v3.1) (2026-12-29) Run both models on one Mac

**A local coding agent.** With `./talk ~/your/repository --local`, Claude Code runs the tools and Qwen3.5-9B
answers through the [portable node](deploy/portable/README.md) on the same Apple GPU as the voice.
The talk starts the node and stops it on exit, or borrows a compatible one. Local sessions have their own
Claude Code profile. The usual command and its provider settings are unchanged.

**Speech gets priority.** While you or the voice speak, the talk aims to send a short signal twice a
second for up to 19 seconds. Each signal delays lower-priority prompt processing for a second.
Generation and running commands continue. A slow response can leave a gap between holds.

In a [comparison with quick follow-ups](benchmarks/results/2026-12-29-local/README.md#reading-long-prompts-alongside-speech),
priority shortened the median wait for a voice reply from 1.62 to 1.43 s. The first long prompt waited
28.70 s for content instead of 7.03 s. Neither setting had a playback gap.

**Limits.** Local mode is experimental. The local agent gets the full turn as a user message, including
when the voice answers a progress question. In six of the first eight unattended comparisons the model changed
the database before permission. In one repeat it emptied the file after the tests passed and rebuilt it.
The local page asks for a decision on Bash, Edit and Write, including the command to run tests.
This does not isolate a command you allow. Read the
[setup guide](python/flatshare_talk/README.md#local-inference) and
[measurements](benchmarks/results/2026-12-29-local/README.md).

**On the page.** In [four of five trials](benchmarks/results/2026-12-29-local/README.md#on-the-page)
that asked for a diagnosis, the agent ran `make test` and we approved the migration and retest
separately. All 20 tests passed in those four runs. Only the English request named the test command.
A test environment error blocked SQLite in the other run. A general request to fix the tests led to
`npm test` in a Python project in both languages. The browser supplied recorded speech and scripted clicks.

**During a test run.** The voice can count compact test output such as `EE...` before the line ends. An
unattended rehearsal refuses a request for a click. Its summary records the first observed change to the
shop database and any missing or empty sample separately, even if the rehearsal is interrupted. In an
ordinary talk, a tool waiting for permission shares one 20-second speech allowance across both sides
of the click. The page shows when the tool is still waiting for you to finish speaking. A new message to
the agent withdraws its pending actions and their approval cards. The agent can propose them again.

## [v3.0](https://github.com/StevenWang-CY/flatshare/releases/tag/v3.0) (2026-12-29): talk with your coding agent while it works

**The talk.** `./talk ~/your/repository` puts you on a call with Claude Code, on a Mac with Apple silicon. The voice is
a full-duplex model that listens while it speaks. Ask how far the tests are, and it answers from what the agent is doing
at that moment. Say "don't touch the database yet", and the agent starts nothing that could change anything before it
has read that. The talk is in English or Chinese, and your voice never leaves the Mac
([how to start](python/flatshare_talk/README.md), [record](benchmarks/results/2026-12-28-talk/README.md)).

**One rule for the whole system.** *Whoever speaks goes first*: in the conversation, in the agent's work, and on the GPU
that calls and agents share. The [README](README.md) and the [architecture](docs/ARCHITECTURE.md) begin with it. The
talk comes first in both. What was all of Flatshare until now is the service behind it, and the [report](docs/REPORT.md)
remains about that.

**vLLM 0.36.** The scheduler builds on vLLM 0.36.0 beside 0.32.0 and 0.33.0, with the same rules and switches. The
package's guide says [how far it is tested there, and how to start it](python/flatshare_vllm/README.md#build-it). The
service still runs 0.32.0.

**Smaller changes**

- The quick start of the scheduler is on [its own page](python/flatshare_vllm/README.md#try-it).
- On every release the patches are the revision of 9 November 2026 of vLLM #65282 and #65283, which have since taken a
  smaller form ([more](python/flatshare_vllm/README.md#one-source-for-the-change)).
- With `flatshare_copy.sm_load_programs` above 0, the engine refuses vLLM's `sync_load_budget_bytes`, whose loads would
  stay on the copy engine. Set one of the two to 0.
- `profile.py check-vllm` runs on vLLM 0.33.0 and later, where it stopped before.

## [v2.0](https://github.com/StevenWang-CY/flatshare/releases/tag/v2.0) (2026-12-27): a queue that holds as sessions are added

**The agents' queue** gives a quarter of the prefill to the request that has waited longest, where it used to serve any
request after 120 s. With more than 24 sessions the requests that reached the 120 s took most of the prefill, and the
queue fell back towards arrival order. In simulation the agents now get 10,386 prompt tokens a second at 40 sessions
instead of 4,651, and the same as before at 24. In return a session that has lost its context waits longer, up to 15
minutes at 40 sessions. On an M5 Max with 10 to 20 agents the queue serves 1.3 to 1.5 times what arrival order does
([record](benchmarks/results/2026-12-26-queue/README.md)).

**One machine with any GPU.** The [portable node](deploy/portable/README.md) runs the engine and the gateway on Apple
silicon, CUDA, ROCm or Intel, and on Apple silicon the speech models too. Its scheduler has KV preemption, held prefill
and the agents' queue. On an M5 Max whose KV cache the agents fill, a call's first token comes after 127 ms instead of
1,852 ([record](benchmarks/results/2026-12-02-mlx/README.md)).

**The documents** are written anew, at less than a third of their length. The [report](docs/REPORT.md) has one name for
each part, and one small package draws every figure and table from the records. The nine decision records are one
[page](docs/DECISIONS.md).

**Half the simulator.** [`flatshare-sim`](crates/flatshare-sim/README.md) keeps what the queue's study and its
calibration need: `run`, `queue` and `replay-log`.

**Smaller changes**

- A tenant with `allow_class_header` may choose a class for each request, up to its `max_class`. A portable node has a
  key for agents with a person waiting.
- A canary needs a finished completion of one token with its usage, and one that times out after a newer success no
  longer marks the engine degraded.
- The voice worker's portable profile waits 2.25 s for a caller who may continue, where the default is 3 s. The worker
  takes calls only while its speech models answer, and `FLATSHARE_STT_MODEL`, `FLATSHARE_TTS_MODEL` and
  `FLATSHARE_TTS_VOICE` name them.
- After a call's first interruption the voice worker counts the stalls of its later turns too. Records from before count
  too few.
- A call that ends while an old gateway process still serves its last request no longer takes its place back after a
  reload, which refused the next call. A turn whose node fails while the gateway drains is retried on the other node.
- A gateway that is idle when it reloads no longer exits before its successor has read where the sessions are. The
  successor could place them anew, on nodes without their context.
- A reload no longer closes a connection that the old process has just accepted. At 2,800 new connections a second it
  dropped about one each time.
- A restarted gateway takes over a socket that a dead one left, and leaves a live one alone.
- A release restarts LiveKit after its binary was upgraded.
- The build writes the whole scheduler to one directory, so an engine needs a single entry on its `PYTHONPATH`.
- The probes install as `flatshare-vllm-probe` and `flatshare-vllm-tail`, run against any model, and report the agents'
  waits and how much of their prompts was computed. From a checkout they are `python/flatshare_vllm/scripts/probe.py`
  and `tail.py`.
- The benchmark's clients connect to loopback directly, also on a host with a system proxy.

### Upgrading from v1.28

- **`flatshare_queue.max_wait_s` is refused.** Set `flatshare_queue.oldest_share`, 0.25 in the serving profile. In a
  profile of your own, `queue_max_wait_s` becomes `queue_oldest_share`.
- **`make` targets that are gone:** `diagrams`, `report-figures`, `brand` (use `make figures`), `demo-video`,
  `reproduce-e1`, `forecast-a100`, `forecast-fitted`, `reproduce-a100` and `check-a100-calibration`.
- **Commands that are gone:** `flatshare-bench e2 report --waterfall` and `--dots`, `deploy/bin/flatshare-forward`, and
  the simulator's `regime`, `hardware`, `forecast` and `mrc`, with the cache policies of `run --arms`.
- **Deployment.** `deploy.sh --adopt` is gone, so move a host that was deployed before v1.6 with v1.28 first. The
  engine's variants `agents-only` and `make-room-v03` are gone, and a host that links one is refused until the link is
  removed. The engine's scheduler is now built in `~/flatshare/cache/scheduler`, so that a rollback finds v1.28's own.
- **To go back to v1.28**, take `allow_class_header` out of `gateway.toml` first.
- **Experiments that are gone**, with their records kept: the reproduction of vLLM's crash with an FP8 KV cache
  (`benchmarks/fp8`), the sweep of the window (`knee.sh`), the quality gate for 4-bit models (`benchmarks/quality`) and
  the voice pipeline's comparisons (`benchmarks/voice`). All are in v1.28.
- **The evaluation's configurations** in `benchmarks/e2/arms` are 35 where they were 133, each named for what it runs.
  `campaign.sh --round N` takes a round's sample of the agents and its order, for which each round had a file.

## Earlier releases

| Version | Date | What it brought |
|---|---|---|
| [v1.28](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.28) | 2026-11-25 | A map in every directory, and what nothing read removed |
| [v1.27](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.27) | 2026-11-10 | Every figure redrawn |
| [v1.26](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.26) | 2026-11-10 | The documents cut to what each reader needs |
| [v1.25](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.25) | 2026-11-09 | The queue and the copy proposed to vLLM |
| [v1.24](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.24) | 2026-11-08 | The agents' queue and the copy: 24 sessions beside the calls instead of 4 |
| [v1.23](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.23) | 2026-11-05 | The pull requests' fixes for two stalls |
| [v1.22](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.22) | 2026-11-04 | The pull requests rebased on vLLM's main |
| [v1.21](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.21) | 2026-11-04 | The pull requests' revision of 3 November |
| [v1.20](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.20) | 2026-11-03 | No hold on a prefill whose encoder outputs are cached |
| [v1.19](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.19) | 2026-11-03 | The pull requests as #65282 and #65283 |
| [v1.18](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.18) | 2026-11-02 | The documents made consistent |
| [v1.17](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.17) | 2026-11-02 | Held decodes |
| [v1.16](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.16) | 2026-11-02 | vLLM 0.33 |
| [v1.15](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.15) | 2026-11-02 | Kept prefixes, late planning, announced turns, blocks before reservations |
| [v1.14](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.14) | 2026-11-01 | A review of the code, and the cause of vLLM's crash with an FP8 KV cache |
| [v1.13](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.13) | 2026-10-30 | The engine in a container |
| [v1.12](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.12) | 2026-10-30 | Draining one node |
| [v1.11](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.11) | 2026-10-30 | Fixes to v1.10 |
| [v1.10](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.10) | 2026-10-30 | The documents easier to read |
| [v1.9](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.9) | 2026-10-30 | Anthropic's Messages API, through which Claude Code connects |
| [v1.8](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.8) | 2026-10-29 | A free line offered to the next call at once |
| [v1.7](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.7) | 2026-10-29 | Two GPU nodes, short steps, and a day of service |
| [v1.6](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.6) | 2026-10-28 | Bounds, deadlines and accounting in the gateway, and immutable releases |
| [v1.5](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.5) | 2026-10-27 | The technical report rewritten |
| [v1.4](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.4) | 2026-10-27 | The code reorganized |
| [v1.3](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.3) | 2026-10-26 | The first public release |
| [v1.2](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.2) | 2026-10-26 | The name Flatshare. The project was Leaseholder before |
| [v1.1](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.1) | 2026-10-26 | The A100 |
| [v1.0](https://github.com/StevenWang-CY/flatshare/releases/tag/v1.0) | 2026-10-26 | KV preemption and held prefill, fixed and measured in rounds |
| [v0.3](https://github.com/StevenWang-CY/flatshare/releases/tag/v0.3) | 2026-10-24 | The scheduler change |
| [v0.1](https://github.com/StevenWang-CY/flatshare/releases/tag/v0.1) | 2026-10-23 | The comparison of what an operator can deploy |
