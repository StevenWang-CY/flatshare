"""The page's server: who may open the line, and what goes over it."""

from __future__ import annotations

import json
from typing import Any

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from flatshare_talk.journal import Journal
from flatshare_talk.page import BLOCK_BYTES, WEB, Page

HOME = "http://127.0.0.1:18090"
SPEECH = b"\1\2" * (BLOCK_BYTES // 2)


class Scene:
    def __init__(self) -> None:
        self.journal = Journal(clock=lambda: 0.0)
        self.page = Page(self.journal, port=18090, key="secret")
        self.heard: list[bytes] = []
        self.told: list[dict[str, Any]] = []
        self.page.hear, self.page.told = self._hear, self._tell
        self.browser = TestClient(self.page.app(), base_url=HOME)

    def _hear(self, block: bytes) -> None:
        self.heard.append(block)

    async def _tell(self, message: dict[str, Any]) -> None:
        self.told.append(message)
        if message == {"type": "speak"}:
            self.page.cue("segment", id="1")
            self.page.sound(b"\1\0" * 480)

    def line(self, key: str = "secret", origin: str | None = HOME) -> Any:
        headers = {"origin": origin} if origin else {}
        address = f"{HOME.replace('http', 'ws')}/line?key={key}"
        return self.browser.websocket_connect(address, headers=headers)


def test_the_page_gets_the_past_and_then_each_event() -> None:
    s = Scene()
    s.journal.note("talk.open", repo="/r/shop")
    with s.line() as line:
        past = json.loads(line.receive_text())
        assert (past["type"], past["now"]) == ("past", 0.0)
        assert [e["event"] for e in past["events"]] == ["talk.open"]
        line.send_text(json.dumps({"type": "speak"}))
        assert json.loads(line.receive_text()) == {"type": "segment", "id": "1"}
        assert line.receive_bytes() == b"\1\0" * 480
        line.send_bytes(SPEECH)
        line.send_bytes(bytes(10))  # no block
        line.send_text(json.dumps({"type": "stop"}))
        line.send_text(json.dumps({"type": "speak"}))
        line.receive_text()
        assert s.heard == [SPEECH]
        assert s.told[1] == {"type": "stop"}


def test_a_permission_preview_is_live_even_after_reconnecting() -> None:
    s = Scene()
    proposal = json.dumps({"command": "make test", "run_in_background": True})
    waiting = {"one": proposal}
    s.page.preview = lambda id: waiting.get(id, "")

    async def ask(message: dict[str, Any]) -> None:
        if message["type"] == "speak":
            s.journal.note("agent.needs", id="one", detail="short")

    s.page.told = ask
    with s.line() as line:
        line.receive_text()
        line.send_text(json.dumps({"type": "speak"}))
        assert json.loads(line.receive_text())["of"]["detail"] == proposal
        with s.line() as next_line:
            assert json.loads(next_line.receive_text())["events"][0]["detail"] == proposal
    waiting.clear()
    with s.line() as after:
        assert json.loads(after.receive_text())["events"][0]["detail"] == "short"
    assert s.journal.events[0]["detail"] == "short"


def test_it_is_said_that_a_page_has_closed() -> None:
    s = Scene()
    with s.line() as line:
        line.receive_text()
        line.send_bytes(SPEECH)
    assert (s.heard, s.told) == ([SPEECH], [{"type": "left"}])


@pytest.mark.parametrize(
    ("key", "origin"),
    [
        ("wrong", HOME),
        ("", HOME),
        ("secret", "https://example.com"),
        ("secret", "http://127.0.0.1:9999"),
        ("secret", None),
    ],
)
def test_nobody_else_opens_the_line(key: str, origin: str | None) -> None:
    with pytest.raises(WebSocketDisconnect) as refused, Scene().line(key, origin):
        pass
    assert refused.value.code == 1008


def test_a_name_that_leads_here_from_outside_is_refused() -> None:
    page = Scene().page
    assert TestClient(page.app(), base_url="http://evil.example:18090").get("/").status_code == 400


def test_the_newest_page_has_the_line() -> None:
    s = Scene()
    with s.line() as first:
        first.receive_text()
        with s.line() as second:
            second.receive_text()
            assert json.loads(first.receive_text()) == {"type": "taken"}
            assert s.told == [{"type": "left"}], "what the first one played is over"
            second.send_text(json.dumps({"type": "speak"}))
            assert json.loads(second.receive_text())["type"] == "segment"
            assert second.receive_bytes() == b"\1\0" * 480
            first.send_text(json.dumps({"type": "click", "id": "old", "allowed": True}))
            second.send_text(json.dumps({"type": "speak"}))
            assert json.loads(second.receive_text())["type"] == "segment"
        assert s.told[-1] == {"type": "left"}
        assert not any(message["type"] == "click" for message in s.told)
        s.told.clear()
    assert not s.told, "the first had left before"


def test_the_page_and_its_files_are_served_and_need_nothing_from_elsewhere() -> None:
    browser = Scene().browser
    index = browser.get("/")
    assert index.status_code == 200
    assert "default-src 'self'" in index.headers["content-security-policy"]
    for path in WEB.iterdir():
        answer = browser.get(f"/web/{path.name}")
        assert "https://" not in answer.text, path.name
        assert answer.headers["cache-control"] == "no-cache", "an update takes effect"
