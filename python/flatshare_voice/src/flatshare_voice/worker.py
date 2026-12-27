"""The voice agent: a LiveKit Agents worker that takes the calls and holds each to its end.

The file follows a call. :func:`main` starts the worker, which takes every call in bench mode and by
capacity in serve mode (:mod:`.admission`). :func:`prewarm` readies a process before a call comes.
:func:`entrypoint` then holds one call in it: it asks for the call's GPU node (:mod:`.nodes`),
connects the speech servers and the language model (:mod:`.plugins`), and starts LiveKit's
``AgentSession``, which runs the conversation until the caller hangs up. Each turn is announced to
the engine (:mod:`.hints`), and what it took is reported (:mod:`.events`).
"""

from __future__ import annotations

import sys

import httpx2 as httpx
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    APIConnectOptions,
    JobContext,
    JobProcess,
    cli,
    room_io,
)
from livekit.agents.voice.agent_session import SessionConnectOptions
from livekit.plugins import silero

from . import events, hints, nodes, plugins
from .admission import Admission, Availability, Monitor, ServiceProbe
from .protocol import AGENT_NAME, room_session_id
from .settings import Settings

INSTRUCTIONS = (
    "You are Ava, the phone assistant of a small neighborhood restaurant. You take reservations, "
    "answer questions about the menu, opening hours and directions, and keep every answer to one "
    "or two short, natural sentences. You are speaking, so never use lists, markdown or emoji."
)

SERVES = frozenset({"start", "dev", "console", "connect"})
"""LiveKit's commands that hold calls. The others, such as ``download-files``, need no settings."""


def main() -> None:
    """LiveKit's command line for the worker. A wrong setting stops it here, before it registers, so
    no call reaches a worker that would fail it."""
    settings = None
    if SERVES.intersection(sys.argv[1:2]):
        try:
            settings = Settings.from_env()
        except ValueError as error:
            sys.exit(f"flatshare-voice-worker: {error}")
    cli.run_app(make_server(settings))


def make_server(settings: Settings | None) -> AgentServer:
    """The server that LiveKit offers the calls to. In bench mode it accepts each, and its load stays
    0, so that other work on a shared host cannot make it look full."""
    server = AgentServer(
        host="127.0.0.1",  # of its health check, which LiveKit puts on every interface
        port=0,
        setup_fnc=prewarm,
        load_fnc=lambda: 0.0,
    )
    accept = None  # LiveKit's default: every call
    if settings is not None:
        server.update_options(num_idle_processes=settings.idle_processes)
        if settings.mode == "serve":
            accept = by_capacity(server, settings).request
    server.rtc_session(entrypoint, agent_name=AGENT_NAME, on_request=accept)
    return server


def by_capacity(server: AgentServer, settings: Settings) -> Admission:
    """Serve mode: calls are taken as :class:`Admission` decides, whose state is kept up to date and
    written to the status file from here on."""

    def running() -> int:
        try:
            return len(server.active_jobs)
        except AttributeError:  # the server has no processes until it runs
            return 0

    probes = [ServiceProbe(settings.llm_uds, settings.probe_path)]
    if settings.check_speech_health:
        sockets = dict.fromkeys((settings.stt_uds, settings.tts_uds))  # one server may do both
        probes += [ServiceProbe(uds, "/health", "speech server") for uds in sockets]
    admission = Admission(
        settings.max_calls,
        running,
        probes=probes,
        drain=settings.drain_file,
        gateway=settings.llm_uds if settings.node_binding else None,
    )
    server.load_fnc = admission.load
    server.update_options(load_threshold=1.0)  # full at max_calls, in LiveKit's dev mode too
    changed = Availability(server).changed
    Monitor(admission, settings.status_file, settings.describe(), changed).start()
    return admission


def prewarm(process: JobProcess) -> None:
    """Load the voice activity detector in a process that waits for a call."""
    process.userdata["vad"] = silero.VAD.load(**Settings.from_env().vad_options())


async def entrypoint(ctx: JobContext) -> None:
    """One call, in a process of its own."""
    settings = Settings.from_env()
    session_id = room_session_id(ctx.job.room.sid)
    binding = await bind(ctx, settings, session_id)

    def to(server: str) -> httpx.AsyncBaseTransport:
        if binding is not None:
            return binding.transport(server)
        return plugins.over(getattr(settings, f"{server}_uds"))

    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=plugins.make_stt(to("stt"), settings.stt_model),
        llm=plugins.make_llm(to("llm"), session_id, settings.llm_model),
        tts=plugins.make_tts(to("tts"), settings.tts_model, settings.tts_voice),
        turn_handling=settings.turn_handling(),
        aec_warmup_duration=settings.aec_warmup_s,
        conn_options=SessionConnectOptions(
            # One retry, not LiveKit's three, so that a stalled turn gives up after two timeouts.
            llm_conn_options=APIConnectOptions(max_retry=1, timeout=settings.llm_timeout)
        ),
    )
    if binding is not None:
        nodes.watch(session, binding)
    await session.start(
        agent=Agent(instructions=INSTRUCTIONS),
        room=ctx.room,
        # A room has one caller. When they hang up the session closes, and the room goes with it.
        room_options=room_io.RoomOptions(delete_room_on_close=True),
        record=False,
    )
    # The caller is heard only from here on, so nothing below misses a turn.
    if settings.turn_hints:
        client = plugins.openai_client(to("llm"))
        ctx.add_shutdown_callback(client.close)
        hints.attach(session, client, model=settings.llm_model, session_id=session_id)
    events.observe(
        ctx, session, session_id, uds=settings.events_socket, turn_events=settings.turn_events
    )


async def bind(ctx: JobContext, settings: Settings, session_id: str) -> nodes.CallBinding | None:
    """Ask for the call's GPU node, and give it back when the job ends. None where every call uses
    the configured sockets: node binding is off, or the gateway has no nodes."""
    if not settings.node_binding:
        return None
    binding = nodes.CallBinding(session_id, settings.llm_uds, settings.stt_uds, settings.tts_uds)
    # Before it asks, so that a job that ends while the gateway answers gives the place back too.
    ctx.add_shutdown_callback(binding.aclose)
    await binding.place("start")
    return binding if binding.has_nodes else None


if __name__ == "__main__":
    main()
