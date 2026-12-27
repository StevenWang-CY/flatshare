"""A call's GPU node, over a gateway that places calls on two nodes, ``gray`` and ``phastform``.

A node's speech servers are sockets beside the configured ones. Gray's text to speech always dies
halfway through a reply.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from livekit.agents import APIConnectOptions, APIError, llm

from flatshare_voice import nodes, plugins

from .fakes import SESSION, FakeSession, Gateway, eventually, frame, gateway, serving
from .mocks import TRANSCRIPT, OpenAIMocks

ONCE = APIConnectOptions(max_retry=0)


class DyingTTS:
    """A node's text to speech whose connection breaks after half of the audio."""

    def __init__(self, pcm: bytes) -> None:
        self.pcm = pcm
        self.requests = 0

    async def speak(self, request: web.Request) -> web.StreamResponse:
        self.requests += 1
        response = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
        await response.prepare(request)
        await response.write(self.pcm[: len(self.pcm) // 2])
        await asyncio.sleep(0.05)
        request.transport.close()
        return response


@pytest.fixture
def speech(sockets: Path) -> Iterator[dict[str, OpenAIMocks]]:
    """The nodes' speech servers, on the sockets that the gateway names."""
    for node in ("gray", "phastform"):
        (sockets / node).mkdir()
    with (
        OpenAIMocks(sockets / "gray", speech_seconds=1.0) as gray,
        OpenAIMocks(sockets / "phastform", speech_seconds=0.2) as phastform,
    ):
        (sockets / "gray-stt.sock").symlink_to(gray.stt_uds)
        (sockets / "phastform-stt.sock").symlink_to(phastform.stt_uds)
        (sockets / "phastform-tts.sock").symlink_to(phastform.tts_uds)
        yield {"gray": gray, "phastform": phastform}


@asynccontextmanager
async def call(sockets: Path) -> AsyncIterator[tuple[Gateway, nodes.CallBinding]]:
    """A gateway, and a call that has asked it for no node yet."""
    async with gateway(sockets) as fake:
        configured = (str(sockets / f"phastform-{server}.sock") for server in ("stt", "tts"))
        binding = nodes.CallBinding(SESSION, fake.path, *configured)
        try:
            yield fake, binding
        finally:
            await binding.aclose()


async def ask(model: Any, conversation: llm.ChatContext) -> None:
    async with model.chat(chat_ctx=conversation, conn_options=ONCE) as stream:
        async for _ in stream:
            pass


def test_a_calls_speech_goes_to_its_node(sockets: Path, speech: dict[str, OpenAIMocks]) -> None:
    async def scenario() -> tuple[Gateway, nodes.CallBinding, str]:
        async with call(sockets) as (fake, binding):
            await binding.place("start")
            stt = plugins.make_stt(binding.transport("stt"))
            heard = await stt.recognize([frame()], conn_options=ONCE)
        return fake, binding, heard.alternatives[0].text

    fake, binding, text = asyncio.run(scenario())
    gray = (str(sockets / "gray-stt.sock"), str(sockets / "gray-tts.sock"))
    assert binding.placement == nodes.Placement("gray", *gray)
    assert text == TRANSCRIPT
    assert [len(speech[node].transcriptions()) for node in ("gray", "phastform")] == [1, 0]
    assert fake.placements == [{"session_id": SESSION, "class": "realtime", "reason": "start"}]
    assert fake.headers[0]["x-session-id"] == SESSION
    assert fake.headers[0]["x-flatshare-class"] == "realtime"
    assert fake.asked == [f"place {SESSION}", f"end {SESSION}"]


def test_a_node_failure_ends_the_reply_and_the_callers_next_speech_asks_for_a_node(
    sockets: Path, speech: dict[str, OpenAIMocks]
) -> None:
    dying = DyingTTS(speech["gray"].speech_pcm)
    route = web.post("/v1/audio/speech", dying.speak)
    session, played = FakeSession(), []

    async def scenario() -> Gateway:
        async with (
            serving(sockets / "gray-tts.sock", [route]),
            call(sockets) as (fake, binding),
        ):
            await binding.place("start")
            nodes.watch(session, binding)
            session.user("speaking")  # the node is well, so this asks for nothing
            stt = plugins.make_stt(binding.transport("stt"))
            tts = plugins.make_tts(binding.transport("tts"))
            retries = APIConnectOptions(max_retry=3, retry_interval=0.05, timeout=5.0)
            with pytest.raises(APIError):
                async with tts.synthesize("Hello there.", conn_options=retries) as stream:
                    async for audio in stream:
                        played.append(audio.frame)
            assert binding.fenced
            binding.node_failed("stt", "it is the same failure")
            with pytest.raises(APIError):
                await stt.recognize([frame()], conn_options=ONCE)
            fake.node = "phastform"
            session.user("listening")
            session.user("speaking")
            await stt.recognize([frame()], conn_options=ONCE)
            async with tts.synthesize("Hello again.", conn_options=ONCE) as stream:
                assert [audio async for audio in stream]
        return fake

    fake = asyncio.run(scenario())
    # The caller heard half of the sentence, once: LiveKit's retries never left the worker.
    assert dying.requests == 1 and session.interruptions == [True]
    pcm = b"".join(bytes(audio.data) for audio in played)
    assert len(pcm) <= len(dying.pcm) // 2 and dying.pcm.startswith(pcm.rstrip(b"\0"))
    # Nothing reached a node until the caller spoke. Then all of it went to the new one.
    assert speech["gray"].transcriptions() == []
    assert len(speech["phastform"].transcriptions()) == 1
    assert len(speech["phastform"].speech_requests()) == 1
    assert [placement["reason"] for placement in fake.placements] == ["start", "node_failed"]
    assert fake.placements[1]["failed_node"] == "gray"


@pytest.mark.parametrize(
    ("chat_error", "stream_error", "fenced"),
    [
        (None, None, False),
        (None, "upstream_unavailable", True),
        (None, "upstream_timeout", True),
        ("upstream_unavailable", None, True),
        ("no_healthy_node", None, True),
        # These are the gateway's own, and say nothing of the node.
        ("in_flight_limit", None, False),
        ("invalid_json", None, False),
    ],
)
def test_the_gateways_answer_to_the_llm_tells_whether_the_node_failed(
    sockets: Path, chat_error: str | None, stream_error: str | None, fenced: bool
) -> None:
    conversation = llm.ChatContext.empty()
    conversation.add_message(role="user", content=TRANSCRIPT)

    async def scenario() -> Gateway:
        async with call(sockets) as (fake, binding):
            fake.chat_error, fake.stream_error = chat_error, stream_error
            await binding.place("start")
            model = plugins.make_llm(binding.transport("llm"), SESSION)
            if chat_error is None and stream_error is None:
                await ask(model, conversation)
            else:
                with pytest.raises(APIError):
                    await ask(model, conversation)
            assert binding.fenced is fenced
            if fenced:  # and the next request does not leave the worker
                with pytest.raises(APIError):
                    await ask(model, conversation)
        return fake

    fake = asyncio.run(scenario())
    assert len(fake.chats) == 1
    assert fake.headers[-1]["x-session-id"] == SESSION
    assert fake.headers[-1]["x-flatshare-class"] == "realtime"


def test_the_conversation_goes_on_whole_at_the_new_node(sockets: Path) -> None:
    said = ["turn 0", "reply 0", "turn 1", "reply 1"]

    async def scenario() -> Gateway:
        async with call(sockets) as (fake, binding):
            await binding.place("start")
            model = plugins.make_llm(binding.transport("llm"), SESSION)
            conversation = llm.ChatContext.empty()
            for number, text in enumerate(said):
                role = "assistant" if number % 2 else "user"
                conversation.add_message(role=role, content=text)
            binding.node_failed("tts", "it broke off")
            fake.node = "phastform"
            binding.turn_started()
            await binding.place("node_failed")  # joins the request that the turn made
            conversation.add_message(role="user", content=TRANSCRIPT)
            await ask(model, conversation)
        return fake

    fake = asyncio.run(scenario())
    assert len(fake.placements) == 2
    [chat] = fake.chats
    assert [message["content"] for message in chat["messages"]] == [*said, TRANSCRIPT]


@pytest.mark.parametrize(
    "wrong",
    [
        {"node": "gray/.."},
        {"stt": "../gray-stt.sock"},
        {"stt": "gray-stt"},
        {"stt": "unix:/elsewhere/gray-stt.sock"},
        {"stt": "/elsewhere/gray-stt.sock"},
        {"session_id": "voice-RM_other"},
        ["gray"],
    ],
)
def test_an_answer_that_names_no_node_of_the_calls_places_it_nowhere(
    sockets: Path, wrong: Any
) -> None:
    right = {"session_id": SESSION, "node": "gray", "stt": "gray-stt.sock", "tts": "gray-tts.sock"}

    async def scenario() -> None:
        async with call(sockets) as (fake, binding):
            fake.placement = right | wrong if isinstance(wrong, dict) else wrong
            await binding.place("start")
            assert binding.placement is None and not binding.fenced
            with pytest.raises(nodes.NodeFailed, match="placed the call on no node"):
                await binding.socket("stt")  # which has asked again
            assert len(fake.placements) == 2
            fake.placement = right
            assert await binding.socket("stt") == str(sockets / "gray-stt.sock")

    asyncio.run(scenario())


def test_a_gateway_that_is_late_is_asked_again_by_the_first_request(sockets, monkeypatch) -> None:
    monkeypatch.setattr(nodes, "TIMEOUT_S", 0.2)

    async def scenario() -> None:
        async with call(sockets) as (fake, binding):
            fake.open.clear()
            await binding.place("start")
            assert binding.placement is None
            fake.open.set()
            assert await binding.socket("stt") == str(sockets / "gray-stt.sock")
            assert [asked["reason"] for asked in fake.placements] == ["start", "unplaced"]

    asyncio.run(scenario())


def test_a_job_that_ends_while_its_call_is_placed_gives_the_place_back(sockets: Path) -> None:
    async def scenario() -> list[str]:
        async with call(sockets) as (fake, binding):
            fake.open.clear()
            placing = asyncio.create_task(binding.place("start"))
            await eventually(lambda: fake.placements)
            await binding.aclose()
            await asyncio.wait([placing])
            return list(fake.asked)

    assert asyncio.run(scenario()) == [f"place {SESSION}", f"end {SESSION}"]


@pytest.mark.parametrize(
    ("refusal", "why"),
    [
        (None, None),
        ("not_found", None),  # it has no nodes
        ("no_call_slot", "no_call_slot"),
        ("placement_full", "placement_full"),
        ("in_flight_limit", "in_flight_limit"),
        ("late", "the gateway did not place the call"),
    ],
)
def test_a_call_is_admitted_when_a_node_takes_it(
    sockets: Path, monkeypatch, refusal: str | None, why: str | None
) -> None:
    monkeypatch.setattr(nodes, "TIMEOUT_S", 0.2)

    async def scenario() -> str | None:
        async with gateway(sockets) as fake:
            if refusal == "late":
                fake.open.clear()
            else:
                fake.refusal = refusal
            return await nodes.admit(fake.path, SESSION)

    refused = asyncio.run(scenario())
    assert (refused is None) if why is None else (why in refused)
