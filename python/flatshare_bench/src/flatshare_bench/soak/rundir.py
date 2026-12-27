"""A soak's directory: its record (soak.json), its log (soak.log) and its events (events.jsonl)."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from typing import Any

from flatshare_bench.e2 import rundir
from flatshare_bench.e2.host import Host


class SoakRecord(rundir.RunRecord):
    STAMP = "%Y-%m-%dT%H:%M:%SZ"

    def write(self) -> None:
        rundir.replace_text(self.path, json.dumps(self.data, indent=1) + "\n")

    def event(self, event: Mapping[str, Any], at: float | None = None) -> None:
        """Keep an event, which happened at ``at`` or now."""
        entry = {"at": round(time.time() if at is None else at, 3), **event}
        with (self.path.parent / "events.jsonl").open("a") as events:
            events.write(json.dumps(entry) + "\n")


def versions(host: Host, gpu_source: Mapping[str, str | None] | None) -> dict[str, Any]:
    """What runs, as of an evaluation's run, and which release the control host serves."""
    current = host.root / "current"  # deploy/bin/flatshare-release links it
    found = rundir.versions(host, gpu_source)
    release = current.resolve().name if current.is_symlink() else None
    return {"source": found.pop("source"), "release": release} | found
