"""The worker's settings: what each is by default, what sets it, and what is refused."""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from typing import Any

import pytest
from livekit.agents import inference
from livekit.agents.voice import turn

from flatshare_voice.settings import LIVEKIT_MIN_DELAY_S, Settings

from .fakes import REPO, RUNTIME, SERVE, SERVING, SOCKETS, settings

GATEWAY = SOCKETS["FLATSHARE_LLM_UDS"]
ENGINE = f"{RUNTIME}/phastform-engine.sock"
"""An engine's own tunnel, which as the LLM's socket bypasses the gateway."""
PORTABLE = SERVE | {"FLATSHARE_SERVING_PROFILE": str(REPO / "deploy/portable/voice.json")}


def serve(directory: Path, **voice: Any) -> dict[str, str]:
    """Serve mode's environment, with a profile whose ``voice`` table is this."""
    path = directory / "serving.json"
    path.write_text(json.dumps({"voice": voice}))
    return SERVE | {"FLATSHARE_SERVING_PROFILE": str(path)}


def test_by_default_every_call_is_taken_with_livekits_own_turn_handling() -> None:
    bench = settings()
    assert (bench.mode, bench.max_calls, bench.audio) == ("bench", None, "synthetic")
    assert (bench.idle_processes, bench.llm_timeout) == (2, 30.0)
    assert bench.llm_model == "Qwen/Qwen3-4B-Instruct-2507-FP8"
    assert bench.vad_options() == {} and bench.aec_warmup_s is None
    handling = bench.turn_handling()
    assert isinstance(handling.pop("turn_detection"), inference.TurnDetector)
    assert handling == {
        "endpointing": {},
        "interruption": {"mode": "vad"},
        "preemptive_generation": {"enabled": True},
    }
    # Bench mode reads no profile.
    assert settings(FLATSHARE_SERVING_PROFILE="/none.json").max_calls is None


def test_serve_mode_takes_the_calls_of_its_profile_on_their_nodes() -> None:
    assert settings(**SERVE).describe() == {
        "mode": "serve",
        "max_calls": 2,
        "audio": "microphone",
        "turn_detection": "model",
        "turn_hints": True,
        "serving_profile": str(SERVING),
        "profile": "rtx-5060-ti-serve",
        "node_binding": True,
        "endpointing_min_delay": None,
        "endpointing_max_delay_s": None,
        "vad_min_silence": None,
    }
    # The scripted callers can be served too, as in a soak.
    soak = settings(**SERVE, FLATSHARE_AUDIO="synthetic", FLATSHARE_TURN_DETECTION="vad")
    assert (soak.audio, soak.turn_detection, soak.max_calls) == ("synthetic", "vad", 2)
    # The portable node has fixed sockets, and serves only while its speech server is well.
    portable = settings(**PORTABLE)
    assert not portable.node_binding and portable.check_speech_health


def test_microphone_audio_takes_more_to_start_and_to_interrupt() -> None:
    microphone = settings(FLATSHARE_AUDIO="microphone")
    assert microphone.vad_options() == {"activation_threshold": 0.6, "min_speech_duration": 0.1}
    assert microphone.aec_warmup_s == 3.0
    handling = microphone.turn_handling()
    assert isinstance(handling["turn_detection"], inference.TurnDetector)
    assert handling["interruption"] == {
        "mode": "vad",
        "min_duration": 0.6,
        "resume_false_interruption": True,
        "false_interruption_timeout": 2.0,
    }
    swept = settings(FLATSHARE_AUDIO="microphone", FLATSHARE_VAD_MIN_SILENCE="0.4")
    assert swept.vad_options() == microphone.vad_options() | {"min_silence_duration": 0.4}


@pytest.mark.parametrize(
    ("env", "delays"),
    [
        ({}, (LIVEKIT_MIN_DELAY_S["model"], 2.5)),
        ({"FLATSHARE_TURN_DETECTION": "vad"}, (LIVEKIT_MIN_DELAY_S["vad"], 3.0)),
        ({"FLATSHARE_TURN_DETECTION": "vad", "FLATSHARE_ENDPOINTING_MIN_DELAY": "0.2"}, (0.2, 3.0)),
        ({"FLATSHARE_AUDIO": "microphone"}, (0.5, 3.0)),
        ({"FLATSHARE_AUDIO": "microphone", "FLATSHARE_ENDPOINTING_MIN_DELAY": "0"}, (0.0, 3.0)),
        (SERVE, (0.5, 3.0)),
        (PORTABLE, (0.5, 2.25)),
    ],
)
def test_a_turn_ends_after_these_delays(env: dict[str, str], delays: tuple[float, float]) -> None:
    # As LiveKit resolves them from the worker's settings and its own defaults.
    handling = settings(**env).turn_handling()
    detector = handling["turn_detection"]
    resolved = turn._resolve_endpointing(handling["endpointing"], turn_detection=detector)
    assert (resolved["mode"], resolved["min_delay"], resolved["max_delay"]) == ("fixed", *delays)


def test_a_profile_sets_the_longest_wait_for_the_end_of_a_turn(tmp_path: Path) -> None:
    env = serve(tmp_path, max_calls=1, audio="microphone", endpointing_max_delay_s=1.5)
    assert settings(**env).describe()["endpointing_max_delay_s"] == 1.5
    expected = {"mode": "fixed", "min_delay": 0.5, "max_delay": 1.5}
    assert settings(**env).turn_handling()["endpointing"] == expected
    # It may not be below the shortest, which depends on what ends a turn.
    env = serve(tmp_path, max_calls=1, audio="synthetic", endpointing_max_delay_s=0.4)
    assert settings(**env).turn_handling()["endpointing"] == {"max_delay": 0.4}
    for shorter in (
        {"FLATSHARE_TURN_DETECTION": "vad"},
        {"FLATSHARE_ENDPOINTING_MIN_DELAY": "0.5"},
    ):
        with pytest.raises(ValueError, match="below the endpointing minimum"):
            settings(**env, **shorter)


@pytest.mark.parametrize(
    ("name", "value", "setting", "expected"),
    [
        ("FLATSHARE_LLM_MODEL", "Qwen/Qwen3-14B-FP8", "llm_model", "Qwen/Qwen3-14B-FP8"),
        ("FLATSHARE_STT_MODEL", "whisper-mlx", "stt_model", "whisper-mlx"),
        ("FLATSHARE_TTS_MODEL", "kokoro-mlx", "tts_model", "kokoro-mlx"),
        ("FLATSHARE_TTS_VOICE", "bm_george", "tts_voice", "bm_george"),
        ("FLATSHARE_AUDIO", "microphone", "audio", "microphone"),
        ("FLATSHARE_TURN_DETECTION", "vad", "turn_detection", "vad"),
        ("FLATSHARE_ENDPOINTING_MIN_DELAY", "0.2", "endpointing_min_delay", 0.2),
        ("FLATSHARE_VAD_MIN_SILENCE", "0.3", "vad_min_silence", 0.3),
        ("FLATSHARE_PREEMPTIVE_GENERATION", "false", "preemptive_generation", False),
        ("FLATSHARE_TURN_HINTS", "true", "turn_hints", True),
        ("FLATSHARE_NODE_BINDING", "on", "node_binding", True),
        ("FLATSHARE_EVENTS", "off", "events", False),
        ("FLATSHARE_LLM_TIMEOUT", "45", "llm_timeout", 45.0),
        ("FLATSHARE_IDLE_PROCESSES", "0", "idle_processes", 0),
        ("FLATSHARE_VOICE_STATUS", "/run/voice.json", "status_file", "/run/voice.json"),
        ("FLATSHARE_VOICE_DRAIN", "/run/voice.drain", "drain_file", "/run/voice.drain"),
    ],
)
def test_each_variable_sets_its_setting(name: str, value: str, setting: str, expected: Any) -> None:
    assert getattr(settings(), setting) != expected
    assert getattr(settings(**{name: value}), setting) == expected


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"FLATSHARE_STT_UDS": ""}, "FLATSHARE_STT_UDS is not set"),
        (
            {"FLATSHARE_VOICE_MODE": "live"},
            "FLATSHARE_VOICE_MODE must be bench or serve, got 'live'",
        ),
        ({"FLATSHARE_AUDIO": "phone"}, "FLATSHARE_AUDIO must be synthetic or microphone"),
        ({"FLATSHARE_TURN_DETECTION": "eou"}, "FLATSHARE_TURN_DETECTION must be model or vad"),
        ({"FLATSHARE_PREEMPTIVE_GENERATION": "off"}, "FLATSHARE_PREEMPTIVE_GENERATION must be"),
        ({"FLATSHARE_EVENTS": "false"}, "FLATSHARE_EVENTS must be on or off"),
        ({"FLATSHARE_NODE_BINDING": "yes"}, "FLATSHARE_NODE_BINDING must be off or on"),
        ({"FLATSHARE_LLM_TIMEOUT": "30s"}, "FLATSHARE_LLM_TIMEOUT must be"),
        ({"FLATSHARE_LLM_TIMEOUT": "0"}, "FLATSHARE_LLM_TIMEOUT must be"),
        ({"FLATSHARE_IDLE_PROCESSES": "four"}, "FLATSHARE_IDLE_PROCESSES must be"),
        ({"FLATSHARE_IDLE_PROCESSES": "-1"}, "FLATSHARE_IDLE_PROCESSES must be"),
        ({"FLATSHARE_ENDPOINTING_MIN_DELAY": "-0.1"}, "FLATSHARE_ENDPOINTING_MIN_DELAY must be"),
        ({"FLATSHARE_ENDPOINTING_MIN_DELAY": "3.5"}, "FLATSHARE_ENDPOINTING_MIN_DELAY must be"),
        ({"FLATSHARE_ENDPOINTING_MIN_DELAY": "soon"}, "FLATSHARE_ENDPOINTING_MIN_DELAY must be"),
        ({"FLATSHARE_VAD_MIN_SILENCE": "0"}, "FLATSHARE_VAD_MIN_SILENCE must be"),
        ({"FLATSHARE_VAD_MIN_SILENCE": "4"}, "FLATSHARE_VAD_MIN_SILENCE must be"),
        # A person's pause inside a sentence would end their turn.
        (
            {"FLATSHARE_AUDIO": "microphone", "FLATSHARE_TURN_DETECTION": "vad"},
            "FLATSHARE_TURN_DETECTION=vad is the synthetic callers",
        ),
        (
            {"FLATSHARE_NODE_BINDING": "on", "FLATSHARE_LLM_UDS": ENGINE},
            "FLATSHARE_NODE_BINDING=on asks the gateway",
        ),
        ({"FLATSHARE_VOICE_MODE": "serve"}, "FLATSHARE_SERVING_PROFILE is not set"),
        (SERVE | {"FLATSHARE_SERVING_PROFILE": "/none.json"}, "is no serving profile's"),
    ],
)
def test_a_wrong_setting_is_refused_by_its_name(env: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        settings(**env)


@pytest.mark.parametrize(
    ("voice", "message"),
    [
        ({"max_calls": None}, "voice.max_calls must be 1 or more"),
        ({"max_calls": 0}, "voice.max_calls must be 1 or more"),
        ({"max_calls": True}, "voice.max_calls must be 1 or more"),
        ({"audio": "phone"}, "FLATSHARE_AUDIO must be"),
        ({"node_binding": "yes"}, "voice.node_binding must be true or false"),
        *(
            ({"endpointing_max_delay_s": wrong}, "voice.endpointing_max_delay_s must be")
            for wrong in (True, None, "1.5", 0, -1, float("nan"), float("inf"))
        ),
        ({"endpointing_max_delay_s": 0.1}, "voice.endpointing_max_delay_s is below"),
    ],
)
def test_a_wrong_profile_is_refused(tmp_path: Path, voice: dict[str, Any], message: str) -> None:
    right = {"max_calls": 1, "audio": "microphone"}
    settings(**serve(tmp_path, **right))
    with pytest.raises(ValueError, match=message):
        settings(**serve(tmp_path, **(right | voice)))
    for key in right:  # neither has a default
        rest = {name: value for name, value in right.items() if name != key}
        with pytest.raises(ValueError, match="is no serving profile's"):
            settings(**serve(tmp_path, **rest))


@pytest.mark.parametrize(
    ("env", "events_socket", "turn_events", "probe_path"),
    [
        ({}, GATEWAY, True, "/ready"),
        ({"FLATSHARE_EVENTS": "off"}, None, True, "/ready"),
        ({"FLATSHARE_LLM_UDS": ENGINE}, None, True, "/health"),
        (SERVE, GATEWAY, False, "/ready"),
    ],
)
def test_what_the_llms_socket_is_told_and_asked(
    env: dict[str, str], events_socket: str | None, turn_events: bool, probe_path: str
) -> None:
    found = settings(**env)
    assert found.events_socket == events_socket
    assert (found.turn_events, found.probe_path) == (turn_events, probe_path)


def test_a_call_asks_for_its_node_in_serve_mode_and_where_a_drop_in_says_so() -> None:
    conf = REPO / "deploy/cyan/variants/node-binding/flatshare-voice-worker.conf"
    drop_in = dict(re.findall(r"^Environment=(\w+)=(.*)$", conf.read_text(), re.MULTILINE))
    assert [
        settings(**env).node_binding
        for env in ({}, drop_in, SERVE, SERVE | {"FLATSHARE_NODE_BINDING": "off"})
    ] == [False, True, True, False]


def test_the_readme_lists_every_variable() -> None:
    read = set(re.findall(r"FLATSHARE_[A-Z_]+", inspect.getsource(Settings.from_env)))
    assert "FLATSHARE_LLM_UDS" in read
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    rows = [line.split("|")[1] for line in readme.splitlines() if line.startswith("|")]
    assert read <= set(re.findall(r"FLATSHARE_[A-Z_]+", " ".join(rows)))
