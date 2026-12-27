"""LiveKit's plugins against mock servers on Unix sockets.

The host of their base URL is in the domain ``.invalid``, which never resolves, so each request that
is answered went through its socket.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from livekit import rtc
from livekit.agents import llm

from flatshare_voice import plugins

from .fakes import REPO, SESSION
from .mocks import FIRST_SENTENCE, TRANSCRIPT, OpenAIMocks


@pytest.fixture
def mocks(sockets: Path) -> Iterator[OpenAIMocks]:
    with OpenAIMocks(
        sockets, token_interval=0.01, stream_seconds=0.1, speech_seconds=0.5
    ) as servers:
        yield servers


def test_an_idle_connection_is_dropped_before_its_server_drops_it() -> None:
    units = [*(REPO / "deploy").glob("**/flatshare-stt.service")]
    units += (REPO / "deploy").glob("**/flatshare-engine.service")
    kept = [re.search(r"KEEP_ALIVE=(\d+)", unit.read_text()) for unit in units]
    assert kept and all(plugins.LIMITS.keepalive_expiry < int(found[1]) for found in kept if found)


def test_the_llm_streams_with_the_calls_headers(mocks: OpenAIMocks) -> None:
    async def chat() -> str:
        model = plugins.make_llm(plugins.over(mocks.llm_uds), SESSION)
        conversation = llm.ChatContext.empty()
        conversation.add_message(role="user", content=TRANSCRIPT)
        async with model.chat(chat_ctx=conversation) as stream:
            text = [chunk.delta.content or "" async for chunk in stream if chunk.delta]
        await model.aclose()
        assert model._client.is_closed()
        return "".join(text)

    assert asyncio.run(chat()).startswith(FIRST_SENTENCE)
    [stream] = mocks.chat_streams()
    assert stream.headers["x-session-id"] == SESSION
    assert stream.headers["x-flatshare-class"] == "realtime"
    assert (stream.body["model"], stream.body["stream"]) == (plugins.LLM_MODEL, True)
    assert stream.completed_at is not None


def test_the_stt_sends_an_utterance_as_a_wav_in_english(mocks: OpenAIMocks) -> None:
    async def recognize() -> str:
        stt = plugins.make_stt(plugins.over(mocks.stt_uds))
        half_a_second = rtc.AudioFrame.create(16_000, 1, 8000)
        return (await stt.recognize([half_a_second])).alternatives[0].text

    assert asyncio.run(recognize()) == TRANSCRIPT
    [request] = mocks.transcriptions()
    assert (request.fields["model"], request.fields["language"]) == (plugins.STT_MODEL, "en")
    assert request.audio_bytes == 44 + 16_000  # the header, and 16-bit samples


def test_the_tts_passes_raw_pcm_on(mocks: OpenAIMocks) -> None:
    async def synthesize() -> list[rtc.AudioFrame]:
        tts = plugins.make_tts(plugins.over(mocks.tts_uds))
        async with tts.synthesize("Hello there.") as stream:
            frames = [audio.frame async for audio in stream]
        await tts.aclose()
        assert tts._client.is_closed()
        return frames

    frames = asyncio.run(synthesize())
    assert {(frame.sample_rate, frame.num_channels) for frame in frames} == {(24_000, 1)}
    pcm = b"".join(bytes(frame.data) for frame in frames)
    silence = len(pcm) - len(mocks.speech_pcm)  # LiveKit ends with 10 ms of it at most
    assert 0 <= silence <= 480 and pcm == mocks.speech_pcm + bytes(silence)
    [request] = mocks.speech_requests()
    expected = {
        "input": "Hello there.",
        "model": plugins.TTS_MODEL,
        "voice": plugins.TTS_VOICE,
        "response_format": "pcm",
    }
    assert request.body | expected == request.body
