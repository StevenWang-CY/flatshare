# Benchmarks

What measured Flatshare, and what it recorded. [BENCHMARKS.md](../docs/BENCHMARKS.md) gives every number by the question
it answers.

| Directory | What it holds |
|---|---|
| [`results/`](results/README.md) | The records, one directory a measurement, each with what ran and how to compute its tables again |
| [`e2/`](e2/README.md) | The main evaluation, calls beside a replay of agent sessions: a file for each configuration, and the script that runs a campaign of them |
| [`a100/`](a100/README.md) | The same comparison on a rented A100 |
| [`flatshare_talk/rehearsal`](../python/flatshare_talk/README.md#rehearse) | A talk without a person: its scenes, the repository they work in, and the script that holds one |
| [`first_sentence.py`](first_sentence.py) | How many tokens a voice agent's first sentences take, which sets the window of held prefill |
| [`perf/`](perf) | The baseline of what the scheduler changes cost a scheduling call (`make perf-make-room`) |

`make figures` draws the documentation's figures from the records and `make tables` prints its tables. `make
reproduce-e2`, `make reproduce-e2-w5` and `make reproduce-e2-a100` compute the records' own tables again. None of them
needs a GPU. The programs are in [`flatshare_bench`](../python/flatshare_bench/README.md), and the probes of the engine
alone in [`flatshare_vllm`](../python/flatshare_vllm/README.md).
