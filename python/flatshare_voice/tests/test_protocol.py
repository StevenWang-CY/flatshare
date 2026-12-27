"""The headers and session ids of a call, against the gateway's own definitions."""

from __future__ import annotations

import json
import re

import pytest

from flatshare_voice.protocol import (
    CLASS_HEADER,
    REALTIME_CLASS,
    SESSION_ID_HEADER,
    realtime_headers,
    room_session_id,
)

from .fakes import REPO

PROTO = REPO / "crates/flatshare-proto"


def test_the_headers_are_those_the_gateway_reads() -> None:
    source = (PROTO / "src/headers.rs").read_text()
    names = dict(re.findall(r'pub const (\w+): &str = "([^"]*)";', source))
    assert SESSION_ID_HEADER.lower() == names["SESSION_ID"]
    assert CLASS_HEADER.lower() == names["CLASS"]
    classes = json.loads((PROTO / "schema/slo_class.schema.json").read_text())["oneOf"]
    assert REALTIME_CLASS in [variant["const"] for variant in classes]


def test_a_calls_session_is_its_rooms() -> None:
    assert room_session_id("RM_a1B2c3") == "voice-RM_a1B2c3"
    with pytest.raises(ValueError, match="room_sid is empty"):
        room_session_id("")


def test_each_request_gets_headers_of_its_own() -> None:
    headers = {"X-Session-ID": "voice-RM_a1B2c3", "X-Flatshare-Class": "realtime"}
    first = realtime_headers("voice-RM_a1B2c3")
    assert first == headers
    first["User-Agent"] = "added by the plugin"
    assert realtime_headers("voice-RM_a1B2c3") == headers


@pytest.mark.parametrize("session_id", ["", "has space", "line\nbreak", "café", "a/b", "x" * 129])
def test_a_session_id_that_the_gateway_refuses_is_refused(session_id: str) -> None:
    with pytest.raises(ValueError, match="invalid session id"):
        realtime_headers(session_id)
