# The main comparison on a rented GPU

What repeats the report's main comparison on another card: one rented host is both GPU node and control host. It ran on
an A100 SXM4 80 GB ([record](../results/2026-10-26-a100/README.md)). [`deploy/a100`](../../deploy/a100/README.md)
prepares the host and copies the records back.

| Path | What it is |
|---|---|
| `run.sh` | The run, block by block: the probes, five rounds of the comparison, then `long-steps` |
| `probes.sh`, `probe_results.py` | The probes of the engine alone, and the table of their results |
| [`campaigns/`](campaigns) | The comparison, with configurations of [`benchmarks/e2`](../e2/README.md), and the same at 2,048-token steps |
| [`arms/`](arms) | The two configurations with 2,048-token steps |

`make reproduce-e2-a100` computes the comparison's table from the committed records.
