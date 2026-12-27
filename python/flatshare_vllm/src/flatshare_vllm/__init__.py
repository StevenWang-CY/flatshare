"""Flatshare's changes to vLLM: the make-room patches (vLLM #65282 and #65283 with the switches of the rest), the
scheduler built from them (build.py) and served with the agents' queue, late planning and the copy path (serve), and
the probes that measure a running engine (probes). ``pr54530`` is the baseline of another pull request.

build.py and the probes also run as scripts, with the standard library only.
"""
