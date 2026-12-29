"""One local gateway for the load and timing trials."""

from __future__ import annotations

import http.client
import json
from collections.abc import Iterator
from urllib.parse import urlsplit

import psutil

from flatshare_talk.local_cli import paired


class Gateway:
    """Keep the node's identity across requests. Check each connection before sending anything."""

    def __init__(self, settings: dict[str, str]) -> None:
        self.model = settings["ANTHROPIC_MODEL"]
        self._process = psutil.Process(int(settings["FLATSHARE_GATEWAY_PID"]))
        self._address = urlsplit(settings["ANTHROPIC_BASE_URL"])
        if self._address.hostname != "127.0.0.1" or not self._address.port:
            raise RuntimeError("The trial needs a loopback gateway.")
        self._headers = {
            "Authorization": "Bearer " + settings["ANTHROPIC_AUTH_TOKEN"],
            **dict(
                line.split(": ", 1) for line in settings["ANTHROPIC_CUSTOM_HEADERS"].splitlines()
            ),
            "Content-Type": "application/json",
        }

    def stream(self, path: str, payload: str) -> Iterator[dict]:
        client = http.client.HTTPConnection(self._address.netloc, timeout=120)
        try:
            client.connect()
            if client.sock is None or not paired(self._process, client.sock):
                raise RuntimeError("The connection does not belong to the trial's gateway.")
            client.request("POST", self._address.path + path, payload, self._headers)
            response = client.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Request failed with HTTP {response.status}")
            for line in response:
                if line.startswith(b"data: {"):
                    event = json.loads(line[6:])
                    if "error" in event:
                        raise RuntimeError("The engine ended the stream with an error")
                    yield event
        finally:
            client.close()
