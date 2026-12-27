"""The soaks (``flatshare-bench soak``): hours of calls and agents on the service as it is deployed, every call and
every scrape kept.

- :mod:`.run`: the soak, step by step, with its :mod:`.options`;
- :mod:`.preflight`: what is checked before it starts;
- :mod:`.load`: the callers and the agents' replay, started again when they end;
- :mod:`.scrape`, :mod:`.guard`: the service's metrics and units, and the GPUs' processes, once a minute;
- :mod:`.rundir`, :mod:`.data`: a soak's directory, written and read;
- :mod:`.summary`: the numbers of each hour and of the whole;
- :mod:`.record`: the compact record to commit.
"""
