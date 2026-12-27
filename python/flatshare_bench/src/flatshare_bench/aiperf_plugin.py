"""The plugins AIPerf 0.13.0 loads for a replay (``plugins.yaml``, entry point group ``aiperf.plugins``).

``flatshare_chat`` is AIPerf's chat endpoint, with each request marked by its session and as an agent's.

``weka_trace_scaled`` is AIPerf's loader of recorded sessions, reading each trace at its own ``block_size``. AIPerf's own
entry forces 64 tokens a block, so on a trace scaled to 2 it would build its prompts from 1/32 of each request's hashes.

AIPerf keeps the datasets it builds only for its own trace types. Importing this module adds ``weka_trace_scaled`` to
them (:func:`cache_datasets`), so that runs that replay the same sessions build their dataset once.
"""

from __future__ import annotations

import hashlib
from importlib import metadata
from pathlib import Path
from typing import Any, Final

from aiperf.common.environment import Environment
from aiperf.common.models import RequestInfo
from aiperf.dataset import mmap_cache
from aiperf.dataset.loader.weka_trace import WekaTraceLoader
from aiperf.endpoints.openai_chat import ChatEndpoint

from flatshare_bench.protocol import agent_body, agent_headers

SCALED_TRACE: Final = "weka_trace_scaled"
PACKAGE: Final = Path(__file__).parent


def session_id(request_info: RequestInfo) -> str:
    """The root of the session tree, which a parent agent and its subagents share. AIPerf draws a new one each time it
    plays a session."""
    return request_info.root_correlation_id or request_info.x_correlation_id


class FlatshareChatEndpoint(ChatEndpoint):
    def get_endpoint_headers(self, request_info: RequestInfo) -> dict[str, str]:
        return super().get_endpoint_headers(request_info) | agent_headers(session_id(request_info))

    def format_payload(self, request_info: RequestInfo) -> dict[str, Any]:
        return super().format_payload(request_info) | agent_body(session_id(request_info))


class WekaTraceScaledLoader(WekaTraceLoader):
    def __init__(self, *, default_block_size: int | None = None, **kwargs: Any) -> None:
        # AIPerf passes the registry's default block size, which would override the trace's own.
        super().__init__(**kwargs)


def cache_namespace(package: Path = PACKAGE) -> str:
    """The directory of these datasets under AIPerf's cache, named by a hash of the package's version, this module and
    ``plugins.yaml``: AIPerf's own key covers the corpus and the settings but no plugin's code, and a dataset built
    before a change to the loader must not be served after it."""
    digest = hashlib.sha256(metadata.version("flatshare-bench").encode())
    for name in ("aiperf_plugin.py", "plugins.yaml"):
        digest.update(b"\0" + (package / name).read_bytes())
    return f"flatshare-{digest.hexdigest()[:12]}"


def cache_datasets() -> None:
    """Have AIPerf keep ``weka_trace_scaled`` datasets, in :func:`cache_namespace`.

    AIPerf 0.13.0 reads the set of types and the directory when it builds a dataset. ``aiperf profile`` imports this
    module while it resolves its configuration, before it forks its services, so its dataset manager has both.
    """
    types = mmap_cache.TRACE_VERBATIM_DATASET_TYPES
    mmap_cache.TRACE_VERBATIM_DATASET_TYPES = types | {SCALED_TRACE}
    base = mmap_cache.cache_dir()
    if base.name != (namespace := cache_namespace()):
        Environment.DATASET.MMAP_CACHE_DIR = base / namespace


cache_datasets()
