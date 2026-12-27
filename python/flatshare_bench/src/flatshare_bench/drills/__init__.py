"""The failure drills (``flatshare-bench drill``), whose scripts are in ops/drills.

- :mod:`.streams`: what the gateway's clients see while its engine dies or the gateway itself restarts;
- :mod:`.cpu_tier`: what the engine's CPU tier holds once it has been filled past its capacity;
- :mod:`.report`: a drill's record as text, and the phases of a server's start from its journal.
"""
