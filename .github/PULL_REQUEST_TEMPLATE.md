## What changes, and why

<!-- Describe the problem, what this change does and why. Link the relevant record or measurement. -->

## What you ran

<!-- Give the commands you ran and their results. Name the runtime and hardware for measurements. -->

## Checklist

- [ ] Each commit has an `[Area]` prefix, an imperative subject and a `Signed-off-by` line (`git commit -s`).
- [ ] A new measurement has a record of its own under `benchmarks/results`.
- [ ] A changed wire type or metric is regenerated (`make schema`, `make metrics`).
- [ ] A changed number in a document cites the record, test or script it comes from.
- [ ] A change to make-room's patches comes from the fork's branches of each vLLM release, as `python/flatshare_vllm/README.md` describes.
