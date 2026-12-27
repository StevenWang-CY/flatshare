"""The names and priorities that the requests carry are those of the Rust crate flatshare-proto."""

from __future__ import annotations

import json
import re

from hosts import REPO

from flatshare_bench.protocol import (
    CLASS_HEADER,
    ENGINE_PRIORITY,
    SESSION_HEADER,
    SloClass,
)

FLATSHARE_PROTO = REPO / "crates" / "flatshare-proto"


def test_wire_names_match_flatshare_proto():
    headers = dict(re.findall(r'pub const (\w+): &str = "([^"]*)";', _source("headers.rs")))
    assert SESSION_HEADER.lower() == headers["SESSION_ID"]
    assert CLASS_HEADER.lower() == headers["CLASS"]
    schema = json.loads((FLATSHARE_PROTO / "schema/slo_class.schema.json").read_text())
    classes = [variant["const"] for variant in schema["oneOf"]]
    assert [c.value for c in SloClass] == classes


def test_class_to_vllm_priority_mapping_matches_flatshare_proto():
    # SloClass::engine_priority; vLLM schedules lower values first.
    source = _source("class.rs")
    arms = source[source.index("fn engine_priority") :].split("}", 1)[0]
    priorities = {
        name.lower(): int(value) for name, value in re.findall(r"Self::(\w+) => (\d+)", arms)
    }
    assert {c.value: p for c, p in ENGINE_PRIORITY.items()} == priorities
    assert sorted(SloClass, key=ENGINE_PRIORITY.__getitem__) == list(SloClass)


def _source(name: str) -> str:
    return (FLATSHARE_PROTO / "src" / name).read_text()
