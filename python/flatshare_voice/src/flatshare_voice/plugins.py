"""LiveKit's OpenAI plugins for the speech servers and the language model, over Unix sockets.

Each server is only a socket file in the worker's network namespace. The factories take the
transport that reaches it: :func:`over` for a fixed socket, or the one of a call's node binding
(:mod:`.nodes`), which picks the socket for each request.
"""

from __future__ import annotations

import httpx2 as httpx
import openai
from livekit.plugins import openai as lk_openai

from .protocol import BASE_URL, realtime_headers

LLM_MODEL = "Qwen/Qwen3-4B-Instruct-2507-FP8"
STT_MODEL = "openai/whisper-large-v3-turbo"
TTS_MODEL = "kokoro"
TTS_VOICE = "af_heart"

LIMITS = httpx.Limits(max_connections=50, max_keepalive_connections=50, keepalive_expiry=55)
"""An idle connection goes after 55 s. The servers close theirs at 60 s, so no turn is sent on a
connection that its server is closing."""
TIMEOUT = httpx.Timeout(connect=15.0, read=5.0, write=5.0, pool=5.0)
"""For a request that names no timeout, such as a plugin's warm-up. A turn's requests all do."""


def over(uds: str) -> httpx.AsyncHTTPTransport:
    """HTTP over the Unix socket ``uds``, whatever proxy the environment names."""
    return httpx.AsyncHTTPTransport(uds=uds, limits=LIMITS)


def openai_client(transport: httpx.AsyncBaseTransport) -> openai.AsyncClient:
    """An OpenAI client over ``transport``. It never retries: the plugins do."""
    return openai.AsyncClient(
        api_key="local",  # the client requires a key, and the servers ignore it
        base_url=BASE_URL,
        max_retries=0,
        http_client=httpx.AsyncClient(transport=transport, timeout=TIMEOUT, follow_redirects=True),
    )


def make_stt(transport: httpx.AsyncBaseTransport, model: str = STT_MODEL) -> lk_openai.STT:
    """Speech to text, one utterance at a time as the voice activity detector cuts them."""
    return lk_openai.STT(model=model, language="en", client=openai_client(transport))


def make_llm(
    transport: httpx.AsyncBaseTransport, session_id: str, model: str = LLM_MODEL
) -> lk_openai.LLM:
    """The language model for one call: its session and class are in the headers of every request."""
    client, headers = openai_client(transport), realtime_headers(session_id)
    llm = lk_openai.LLM(model=model, client=client, extra_headers=headers)
    llm._owns_client = True  # so that aclose() closes it
    return llm


def make_tts(
    transport: httpx.AsyncBaseTransport, model: str = TTS_MODEL, voice: str = TTS_VOICE
) -> lk_openai.TTS:
    """Text to speech, as raw 24 kHz PCM."""
    client = openai_client(transport)
    tts = lk_openai.TTS(model=model, voice=voice, response_format="pcm", client=client)
    tts._owns_client = True  # so that aclose() closes it
    return tts
