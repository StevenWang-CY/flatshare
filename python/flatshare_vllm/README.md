# flatshare-vllm

The scheduler that Flatshare runs in vLLM: the patches, the module beside them, the build, and the clients that probe an
engine. [ARCHITECTURE.md](../../docs/ARCHITECTURE.md#the-engine) says what each part decides, and
[PRODUCTION.md](../../docs/PRODUCTION.md#the-engine) how to set it.

```text
src/flatshare_vllm/
  build.py      writes the scheduler from the installed vLLM and the patches
  make-room/    the patches, for vLLM 0.32.0 and, in v0.33.0/ and v0.36.0/, for those releases
  serve/        late planning, the agents' queue, the faster loads, and the class that starts them
  probes/       clients that measure an engine under pressure
  pr54530/      vLLM #54530 on 0.32.0, a configuration the evaluation compares with
```

## Try it

In an environment with vLLM 0.33 or 0.32, or 0.36 with `--block-size 16` added ([why](#build-it)), from the root of this
repository:

```sh
python python/flatshare_vllm/src/flatshare_vllm/build.py make-room ~/flatshare-scheduler

PYTHONPATH=~/flatshare-scheduler vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --max-model-len 32768 --max-num-seqs 256 --max-num-batched-tokens 256 \
  --scheduling-policy priority --enable-prefix-caching \
  --scheduler-cls flatshare_make_room_serve.AsyncScheduler \
  --additional-config.make_room.max_preemptions_per_step 2 \
  --additional-config.make_room.budget_cap true \
  --additional-config.make_room.budget_cap_tokens 48 \
  --additional-config.make_room.decode_hold_tokens 48 \
  --additional-config.flatshare_queue.oldest_share 0.25
```

Send `"priority": 0` with a call's requests and `"priority": 2` with background work. To see the difference, run the
probe against vLLM with and without the scheduler. It fills the KV cache with long requests and times a voice turn:

```sh
python python/flatshare_vllm/scripts/probe.py http://127.0.0.1:8000 kv
```

On an RTX 5060 Ti with the FP8 checkpoint, the turn's first token comes after 1.78 s on vLLM and 0.19 s with the
scheduler, measured before the queue was added
([record](../../benchmarks/results/2026-11-02-port-v0.33.0/README.md)). [PRODUCTION.md](../../docs/PRODUCTION.md) adds
the gateway and the CPU tier, without which a preempted request is computed again.

## Build it

```sh
python src/flatshare_vllm/build.py make-room OUT_DIR
```

The build finds the vLLM of the Python that runs it and applies three patches to a copy of its `scheduler.py`. It writes
the result to `OUT_DIR`, with the modules of `serve/` beside it. An engine with `OUT_DIR` on `PYTHONPATH` loads it with
`--scheduler-cls flatshare_make_room_serve.AsyncScheduler`, or `.Scheduler` where the engine runs one step at a time, as
on Metal. `flatshare_make_room_scheduler` is the patched scheduler alone, without the queue, late planning and the copy.

A patch must apply at its exact lines, or the build fails and names the hunk. Each supported release has patches of its
own, and the build refuses a vLLM it has none for. Labels such as `+cpu`, `+xpu` and `+rocm100` count as their release.

vLLM 0.36.0 is tested on the CPU and not yet run on a GPU. Start it with `--block-size 16`: its default block is 64
tokens, and every measurement of Flatshare used 16. Leave its `--async-scheduling-depth` at 2, the default: with more,
an engine with late planning does not start, and any other can preempt more agents than a call needs.

Every part is off until `--additional-config` turns it on. The serving class writes the configuration in effect, with
the hash of each module, to the file that `FLATSHARE_ENGINE_EFFECTIVE` names.

## One source for the change

| Patch | What it adds | Where it comes from |
|---|---|---|
| `63350.patch` | KV preemption | [#65282](https://github.com/vllm-project/vllm/pull/65282), first opened as #63350 |
| `63351.patch` | Held prefill | [#65283](https://github.com/vllm-project/vllm/pull/65283), first opened as #63351 |
| `variant.patch` | Held decodes, kept prefixes, announced turns, blocks before reservations, a reserve for the calls, and the switches as keys of `--additional-config` | Only here |

On every release the first two patches are the pull requests' revision of 9 November 2026, which `variant.patch` builds
on. The pull requests have since been cut to a smaller form. Flatshare stays with the earlier one, so that every release
has the same rules.

The fork [StevenWang-CY/vllm](https://github.com/StevenWang-CY/vllm) has a branch for each patch on each release:
`v0.36.0-priority-kv-preemption`, `v0.36.0-priority-prefill-hold` and `v0.36.0-flatshare-make-room`, and the same for
v0.32.0 and v0.33.0. A change to a rule is made there, on every release. `scripts/make-room-patches.sh CLONE` writes the
patches from the branches, with `BASE=v0.33.0` or `BASE=v0.36.0` for the later two. The headers of the patches say where
a release made the port differ.

Two open pull requests by others propose what the queue and the faster loads need from vLLM.
[#74251](https://github.com/vllm-project/vllm/pull/74251) counts the CPU tier's hits, and
[#69923](https://github.com/vllm-project/vllm/pull/69923) copies a step's own data without the copy engine, so that no
load delays it. Flatshare's own drafts, [#66558](https://github.com/vllm-project/vllm/pull/66558) and
[#66527](https://github.com/vllm-project/vllm/pull/66527), are closed in their favor.

`make test-trace` holds `variant.patch` to the two rules alone: it runs the patches with and without it over the same
requests on vLLM's own scheduler, and every step must schedule, preempt and cache the same. `make compat-upstream` says
whether the pull requests still merge into vLLM's main, whether the patches apply to vLLM's newest release, and with
`TORCH_PYTHON=PY`, whether the pull requests' tests pass on main.

## Probe an engine

The probes need only the engine's address, `unix:PATH` or `http://HOST:PORT`, and run in an environment of their own:

```sh
cd python/flatshare_vllm
uv run --extra probes flatshare-vllm-probe "unix:$node/engine.sock" kv
uv run --extra probes flatshare-vllm-tail "unix:$node/engine.sock" 240 pool fresh --reply 48
```

`scripts/probe.py` and `scripts/tail.py` are the same two, run from the checkout with the engine's own Python.

- **`flatshare-vllm-probe`** times one call against agents that hold the KV cache (`kv`) or that prefill (`prefill`).
- **`flatshare-vllm-tail`** runs two callers beside agents that each send their next request within 3 s of a reply. It
  gives the calls' first tokens and replies, the agents' waits and what they were served, and with
  `--enable-prompt-tokens-details` on the engine, how much of the prompts was computed. A failed turn counts as 30 s.

The [portable guide](../../deploy/portable/README.md#compare-two-settings) says how to compare two settings with them.

## Tests

| Command | What it runs |
|---|---|
| `make test-vllm` | The build against both the patches and `git apply`, late planning, the probes against a stand-in engine, the portable node. No torch |
| `make test-make-room TORCH_PYTHON=PY` | Every rule, the queue, the copy and the gateway's reply caps on vLLM's own scheduler, on a CPU |
| `make test-trace TORCH_PYTHON=PY` | The schedules against the first two patches alone, with mutants that must differ |
| `make test-make-room-ci` | The last two in the pinned environment, on Linux x86-64 |
| `make perf-make-room TORCH_PYTHON=PY` | What the patches cost a scheduling call, against the committed baseline |

`VLLM_REF=v0.33.0` or `VLLM_REF=v0.36.0` runs each on that release. The baseline holds for the CPU it names. On another,
measure one first with `UPDATE=1 PERF_BASELINE=build/perf-baseline.json`, and check against that.
