"""MLX Audio's speech API, ready once both configured models have served real audio."""

import io
import os
import wave
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from mlx_audio.server import app as backend


async def warm_speech(client: httpx.AsyncClient) -> None:
    speech = await client.post(
        "/v1/audio/speech",
        json={
            "model": os.environ["FLATSHARE_TTS_MODEL"],
            "voice": os.environ.get("FLATSHARE_TTS_VOICE", "af_heart"),
            "input": "Ready for a call.",
            "response_format": "wav",
        },
    )
    speech.raise_for_status()
    with wave.open(io.BytesIO(speech.content)) as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (24000, 1, 2):
            raise ValueError("the voice worker requires 24 kHz mono, 16-bit synthesis")
        if not audio.getnframes():
            raise ValueError("synthesis returned no audio")
    transcript = await client.post(
        "/v1/audio/transcriptions",
        data={"model": os.environ["FLATSHARE_STT_MODEL"]},
        files={"file": ("ready.wav", speech.content, "audio/wav")},
    )
    transcript.raise_for_status()
    if not transcript.json()["text"].strip():
        raise ValueError("transcription returned no words for synthesized speech")


@asynccontextmanager
async def lifespan(app):
    async with backend.router.lifespan_context(backend):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=backend), base_url="http://speech"
        ) as client:
            await warm_speech(client)
        yield


app = FastAPI(lifespan=lifespan, openapi_url=None)


@app.get("/health")
async def health():
    return {"status": "ready"}


app.mount("/", backend)
