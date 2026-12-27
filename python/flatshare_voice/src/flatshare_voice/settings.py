"""The worker's settings: its environment and, in serve mode, the serving profile's ``voice`` table.

The package's README describes each variable. Every value is checked as it is read, and the error
names the setting, so a worker with a wrong one stops before it is offered a call.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from livekit.agents import inference

from . import plugins

ENGINE_SOCKET = "-engine.sock"
"""How the name of a tunnel to an engine ends. As the LLM's socket, it bypasses the gateway."""

LIVEKIT_MIN_DELAY_S = {"model": 0.3, "vad": 0.5}
"""LiveKit 1.8.8's shortest wait before a turn ends, by what detects its end."""

AUDIO: dict[str, dict[str, Any]] = {
    # The scripted callers of the evaluation, with Silero's and LiveKit's defaults. They play files,
    # so there is no echo to wait out.
    "synthetic": {
        "vad": {},
        "endpointing": {},
        "interruption": {"mode": "vad"},
        "aec_warmup_s": None,
    },
    # Real callers. Speech must be clearer and longer than by default to count, and longer still to
    # interrupt the agent, so a click or a door does not. When no words follow an interruption
    # within 2 s, the reply goes on. Nothing interrupts the agent's first 3 s of speech, while its
    # echo from a loudspeaker is not cancelled yet.
    "microphone": {
        "vad": {"activation_threshold": 0.6, "min_speech_duration": 0.1},
        "endpointing": {"mode": "fixed", "min_delay": 0.5, "max_delay": 3.0},
        "interruption": {
            "mode": "vad",
            "min_duration": 0.6,
            "resume_false_interruption": True,
            "false_interruption_timeout": 2.0,
        },
        "aec_warmup_s": 3.0,
    },
}
"""What a kind of caller needs: the options of Silero's voice activity detector (VAD), LiveKit's
endpointing and interruption handling, and its echo warm-up. A key left out keeps LiveKit's default.
The VAD detects the interruptions in both, because LiveKit's adaptive detection runs in its cloud,
which the worker's network namespace cannot reach."""

NUMBERS = {
    "FLATSHARE_IDLE_PROCESSES": (int, lambda n: n >= 0, "a count of 0 or more"),
    "FLATSHARE_LLM_TIMEOUT": (float, lambda s: 0 < s < math.inf, "seconds above 0"),
    "FLATSHARE_ENDPOINTING_MIN_DELAY": (float, lambda s: 0 <= s <= 3, "seconds from 0 to 3"),
    "FLATSHARE_VAD_MIN_SILENCE": (float, lambda s: 0 < s <= 3, "seconds above 0, at most 3"),
}
"""The settings that are numbers: their type, the values they take, and how an error says it."""

STATUS = (
    "mode",
    "max_calls",
    "audio",
    "turn_detection",
    "turn_hints",
    "serving_profile",
    "profile",
    "node_binding",
    "endpointing_min_delay",
    "endpointing_max_delay_s",
    "vad_min_silence",
)
"""The settings in the worker's status file. deploy/bin/serving-check compares them with the profile."""


@dataclass(frozen=True)
class Settings:
    """What the worker runs with. The defaults are in :meth:`from_env`."""

    mode: str
    """``serve`` takes calls by capacity, and ``bench`` every call."""
    max_calls: int | None
    serving_profile: str | None
    """The path of serve mode's profile. ``profile`` is its name."""
    profile: str | None
    check_speech_health: bool
    node_binding: bool

    llm_uds: str
    stt_uds: str
    tts_uds: str
    llm_model: str
    stt_model: str
    tts_model: str
    tts_voice: str
    llm_timeout: float

    audio: str
    """A key of :data:`AUDIO`."""
    turn_detection: str
    """What ends a turn: LiveKit's local ``model``, or a fixed pause after speech (``vad``)."""
    # Where they are set, these pauses replace the audio configuration's.
    endpointing_min_delay: float | None
    endpointing_max_delay_s: float | None
    vad_min_silence: float | None
    preemptive_generation: bool
    turn_hints: bool
    events: bool

    idle_processes: int
    status_file: str | None
    drain_file: str | None

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Settings:
        """The settings in ``env``. One that is missing or wrong is a ValueError that names it."""
        for name in ("FLATSHARE_LLM_UDS", "FLATSHARE_STT_UDS", "FLATSHARE_TTS_UDS"):
            if not env.get(name):
                raise ValueError(f"{name} is not set: the worker reaches its servers by sockets")
        mode = _choice(env, "FLATSHARE_VOICE_MODE", "bench", "serve")
        path = env.get("FLATSHARE_SERVING_PROFILE") if mode == "serve" else None
        serving = _serving_profile(path) if mode == "serve" else {}
        return cls(
            mode=mode,
            max_calls=serving.get("max_calls"),
            serving_profile=path,
            profile=serving.get("profile"),
            check_speech_health=serving.get("check_speech_health", False),
            node_binding=_switch(
                env, "FLATSHARE_NODE_BINDING", "on", "off", serving.get("node_binding", False)
            ),
            llm_uds=env["FLATSHARE_LLM_UDS"],
            stt_uds=env["FLATSHARE_STT_UDS"],
            tts_uds=env["FLATSHARE_TTS_UDS"],
            llm_model=env.get("FLATSHARE_LLM_MODEL") or plugins.LLM_MODEL,
            stt_model=env.get("FLATSHARE_STT_MODEL") or plugins.STT_MODEL,
            tts_model=env.get("FLATSHARE_TTS_MODEL") or plugins.TTS_MODEL,
            tts_voice=env.get("FLATSHARE_TTS_VOICE") or plugins.TTS_VOICE,
            # LiveKit's own limit is 10 s, and a long prompt that no cache holds takes more.
            llm_timeout=_number(env, "FLATSHARE_LLM_TIMEOUT", 30.0),
            audio=env.get("FLATSHARE_AUDIO") or serving.get("audio", "synthetic"),
            turn_detection=_choice(env, "FLATSHARE_TURN_DETECTION", "model", "vad"),
            endpointing_min_delay=_number(env, "FLATSHARE_ENDPOINTING_MIN_DELAY"),
            endpointing_max_delay_s=serving.get("endpointing_max_delay_s"),
            vad_min_silence=_number(env, "FLATSHARE_VAD_MIN_SILENCE"),
            preemptive_generation=_switch(
                env, "FLATSHARE_PREEMPTIVE_GENERATION", "true", "false", True
            ),
            turn_hints=_switch(
                env, "FLATSHARE_TURN_HINTS", "true", "false", serving.get("turn_hints", False)
            ),
            events=_switch(env, "FLATSHARE_EVENTS", "on", "off", True),
            idle_processes=_number(env, "FLATSHARE_IDLE_PROCESSES", 2),
            status_file=env.get("FLATSHARE_VOICE_STATUS") or None,
            drain_file=env.get("FLATSHARE_VOICE_DRAIN") or None,
        )

    def __post_init__(self) -> None:
        """Refuse settings that contradict one another."""
        if self.audio not in AUDIO:
            raise ValueError(f"FLATSHARE_AUDIO must be {' or '.join(AUDIO)}, got {self.audio!r}")
        if self.audio == "microphone" and self.turn_detection == "vad":
            raise ValueError(
                "FLATSHARE_TURN_DETECTION=vad is the synthetic callers' fixed endpointing; the "
                "microphone configuration ends a turn by the end-of-turn model (unlink vad-turns)"
            )
        if self.node_binding and self.bypasses_gateway:
            raise ValueError(
                "FLATSHARE_NODE_BINDING=on asks the gateway for each call's node, but "
                "FLATSHARE_LLM_UDS bypasses it: set FLATSHARE_NODE_BINDING=off"
            )
        shortest = self.endpointing_min_delay
        if shortest is None:
            livekits = LIVEKIT_MIN_DELAY_S[self.turn_detection]
            shortest = AUDIO[self.audio]["endpointing"].get("min_delay", livekits)
        if self.endpointing_max_delay_s is not None and self.endpointing_max_delay_s < shortest:
            raise ValueError("voice.endpointing_max_delay_s is below the endpointing minimum")

    def turn_handling(self) -> dict[str, Any]:
        """LiveKit's turn handling: what ends a turn, and what interrupts the agent."""
        audio = AUDIO[self.audio]
        endpointing = dict(audio["endpointing"])
        if self.endpointing_min_delay is not None:
            endpointing["min_delay"] = self.endpointing_min_delay
        if self.endpointing_max_delay_s is not None:
            endpointing["max_delay"] = self.endpointing_max_delay_s
        return {
            # The model that runs here: LiveKit's larger ones run in its cloud.
            "turn_detection": "vad"
            if self.turn_detection == "vad"
            else inference.TurnDetector(version="v1-mini"),
            "endpointing": endpointing,
            "interruption": dict(audio["interruption"]),
            "preemptive_generation": {"enabled": self.preemptive_generation},
        }

    def vad_options(self) -> dict[str, float]:
        """The options of Silero's voice activity detector."""
        options = dict(AUDIO[self.audio]["vad"])
        if self.vad_min_silence is not None:
            options["min_silence_duration"] = self.vad_min_silence
        return options

    @property
    def aec_warmup_s(self) -> float | None:
        return AUDIO[self.audio]["aec_warmup_s"]

    @property
    def bypasses_gateway(self) -> bool:
        """Whether the LLM's socket is an engine's own, which has no events, nodes or ``/ready``."""
        return self.llm_uds.endswith(ENGINE_SOCKET)

    @property
    def probe_path(self) -> str:
        """Where the LLM's socket says whether the engine serves."""
        return "/health" if self.bypasses_gateway else "/ready"

    @property
    def events_socket(self) -> str | None:
        """Where a call's lifecycle events go, if anywhere."""
        return self.llm_uds if self.events and not self.bypasses_gateway else None

    @property
    def turn_events(self) -> bool:
        """Whether each turn's events go out too. Only the policies that the evaluation compares
        read them. A serving gateway acts on the call's end alone."""
        return self.mode == "bench"

    def describe(self) -> dict[str, Any]:
        """The settings for the status file."""
        return {name: getattr(self, name) for name in STATUS}


def _serving_profile(path: str | None) -> dict[str, Any]:
    """The ``voice`` table of the serving profile at ``path``, with the profile's name."""
    if not path:
        raise ValueError(
            "FLATSHARE_SERVING_PROFILE is not set: serve mode admits the calls its serving.json names"
        )
    where = f"FLATSHARE_SERVING_PROFILE {path}"
    switches = {"turn_hints": False, "check_speech_health": False, "node_binding": True}
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        voice = {"profile": document.get("profile"), **switches, **document["voice"]}
        max_calls, _ = voice["max_calls"], voice["audio"]  # the two that have no default
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{where} is no serving profile's serving.json: {error!r}") from None
    if type(max_calls) is not int or max_calls < 1:
        raise ValueError(f"{where}: voice.max_calls must be 1 or more")
    for name in switches:
        if not isinstance(voice[name], bool):
            raise ValueError(f"{where}: voice.{name} must be true or false")
    if "endpointing_max_delay_s" in voice:
        maximum = voice["endpointing_max_delay_s"]
        if type(maximum) not in (int, float) or not 0 < maximum < math.inf:
            raise ValueError(f"{where}: voice.endpointing_max_delay_s must be seconds above 0")
    return voice


def _choice(env: Mapping[str, str], name: str, *choices: str) -> str:
    """Setting ``name``, one of ``choices``. The first is the default."""
    value = env.get(name, choices[0])
    if value not in choices:
        raise ValueError(f"{name} must be {' or '.join(choices)}, got {value!r}")
    return value


def _switch(env: Mapping[str, str], name: str, on: str, off: str, default: bool) -> bool:
    return _choice(env, name, *((on, off) if default else (off, on))) == on


def _number(env: Mapping[str, str], name: str, default: float | None = None) -> Any:
    """Setting ``name`` of :data:`NUMBERS`. One without a default may also be empty."""
    kind, valid, what = NUMBERS[name]
    text = env.get(name, "" if default is None else str(default))
    if not text and default is None:
        return None
    try:
        value = kind(text)
    except ValueError:
        value = math.nan
    if not valid(value):
        raise ValueError(f"{name} must be {what}, got {text!r}")
    return value
