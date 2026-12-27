# flatshare-stats

The statistics that Flatshare publishes, each defined once, with the standard library only.

| Function | What it gives |
|---|---|
| `quantiles(samples, n=100)` | Percentiles by linear interpolation between the closest ranks, as numpy's default |
| `summarize(values)` | Count, mean, p10, p50, p90, p95 and p99 |
| `percentiles(samples, censored=0)` | Count, p50, p95 and p99 of voice-to-voice samples, with how many are censored |
| `v2v_samples(turns, timeout_ms)` | The voice-to-voice samples of the callers' turns, a reply that never came counted at the timeout |
| `replies(turns, quiet_ms=1000)` | How the replies ended, how long they were, and their pauses |
| `metric_samples(exposition, names=None)` | The samples of a Prometheus exposition |
