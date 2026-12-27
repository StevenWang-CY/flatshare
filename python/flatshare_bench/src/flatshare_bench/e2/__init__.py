"""The evaluation (``flatshare-bench e2``): voice-to-voice latency beside coding agents, one configuration a run.

- :mod:`.arm`: a configuration's file;
- :mod:`.run`: one run, step by step, on the control host;
- :mod:`.host`, :mod:`.configure`: that host's settings and units, and what a run changes on it;
- :mod:`.engine`: the GPU node's engine, checked against the file;
- :mod:`.replay`, :mod:`.tools`: the agents' replay, and the programs a run starts;
- :mod:`.rundir`, :mod:`.summary`: a run's directory, and the numbers taken from it;
- :mod:`.record`: the compact record to commit;
- :mod:`.report`, :mod:`.frontier`: the comparison of several runs, and its two files.
"""
