"""The callers' sound: their rendered lines, what they hear, and a call's recording."""

from __future__ import annotations

import asyncio
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from flatshare_voice.audio import (
    AgentAudio,
    AgentState,
    Clip,
    Recorder,
    resample,
    upsample_track,
    write_wav,
)
from flatshare_voice.bots import Corpus
from flatshare_voice.callers import BARGE_IN_LINES, TURN_LINES, VOICES, render

from .fakes import tone
from .mocks import OpenAIMocks


def test_the_corpus_is_rendered_for_the_callers_microphone(sockets: Path, tmp_path: Path) -> None:
    with OpenAIMocks(sockets, speech_seconds=0.5) as mocks:
        manifest = render("http://localhost/v1", tmp_path, uds=mocks.tts_uds)
        requests = [request.body for request in mocks.speech_requests()]
    assert [request["input"] for request in requests] == [*TURN_LINES, *BARGE_IN_LINES]
    assert {request["voice"] for request in requests} == set(VOICES)
    assert {(request["model"], request["response_format"]) for request in requests} == {
        ("kokoro", "pcm")
    }
    assert manifest == json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["turn-00"] == {
        "kind": "turn",
        "text": TURN_LINES[0],
        "voice": VOICES[0],
        "duration_s": 0.9,  # 0.5 s of speech, with 0.2 s of silence on each side
    }
    with wave.open(str(tmp_path / "turn-00.wav")) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16_000, 1, 2)
    corpus = Corpus(tmp_path)
    assert (len(corpus.turns), len(corpus.barge_ins)) == (len(TURN_LINES), len(BARGE_IN_LINES))
    clip = corpus.turns[0]
    assert (clip.name, clip.onset_frame, clip.offset_frame) == ("turn-00", 20, 70)


def test_a_clip_of_another_format_is_refused(tmp_path: Path) -> None:
    write_wav(tmp_path / "clip.wav", tone(300, 0.1, 24_000), 24_000)
    with pytest.raises(ValueError, match="expected 16 kHz mono 16-bit PCM"):
        Clip.load("clip", tmp_path / "clip.wav")


def test_resampling_keeps_the_speech_band_and_lets_nothing_fold_into_it() -> None:
    def loudest(pcm: np.ndarray) -> int:
        middle = len(pcm) // 8  # without the edges, where the filter starts and stops
        return int(np.abs(pcm[middle:-middle].astype(int)).max())

    speech = resample(tone(440, 1.0, 24_000), 2, 3)
    assert len(speech) == 16_000 and abs(loudest(speech) - 10_000) < 100
    assert loudest(resample(tone(11_000, 1.0, 24_000), 2, 3)) < 30  # above the new 8 kHz
    back = resample(speech, 3, 2)
    assert len(back) == 24_000 and abs(loudest(back) - 10_000) < 150
    assert np.argmax(np.abs(np.fft.rfft(back))) == 440  # a bin is 1 Hz


def test_a_call_is_upsampled_a_stretch_at_a_time_and_comes_out_the_same() -> None:
    silence = np.zeros(4001, dtype=np.int16)
    line = tone(300, 0.5, 16_000)
    call = np.concatenate([silence, line, silence[:100], line[:999], silence])
    for track in (call, silence):
        assert np.array_equal(upsample_track(track), resample(track, 3, 2))


def test_a_recorded_track_keeps_its_frames_together_and_its_gaps() -> None:
    recorder = Recorder(1000)  # a frame is 10 samples, for 10 ms
    # Three frames come in a burst, one on time, one a millisecond late, and one after a gap.
    for number, at in enumerate((0.025, 0.0251, 0.0252, 0.030, 0.041, 0.080), 1):
        recorder.add(at, np.full(10, number, dtype=np.int16))
    heard = recorder.signal(0.0, 100)
    assert list(heard[:50]) == [number for number in range(1, 6) for _ in range(10)]
    assert not heard[50:80].any() and list(heard[80:90]) == [6] * 10


def test_a_replys_pauses_are_the_quiet_between_its_spans() -> None:
    heard = AgentAudio()
    heard.spans = [[1.0, 1.8], [2.0, 2.5], [3.2, 3.6], [9.0, 9.5]]
    for shortest, gaps in ((0.3, [0.7]), (0.1, [0.2, 0.7])):
        assert heard.gaps_between(1.0, 4.0, shortest) == pytest.approx(gaps)
    assert heard.gaps_between(9.0, 9.5, 0.1) == []


@pytest.mark.parametrize("uptime", [0.0, 38207125.0])  # over a year, a nanosecond is lost
def test_the_agents_state_says_when_it_stops_speaking(uptime: float) -> None:
    state = AgentState()
    for at, name in ((1, "listening"), (1.5, "listening"), (2, "speaking"), (4, "listening")):
        state.record(name, at=uptime + at)
    assert state.changes == [
        (uptime + at, name) for at, name in ((1, "listening"), (2, "speaking"), (4, "listening"))
    ]

    def left_after(at: float) -> float | None:
        return asyncio.run(state.left_speaking_after(uptime + at, 0.05))

    # The state may come before the caller hears the reply, or after.
    assert left_after(1.5) == left_after(2.5) == uptime + 4
    assert left_after(4.5) is None
