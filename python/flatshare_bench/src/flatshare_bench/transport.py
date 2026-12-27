"""How the tools reach a server: by its address, ``http://host:port``, or ``unix:`` and the path of its socket.

The deployment keeps its sockets in ``$XDG_RUNTIME_DIR/flatshare``: the gateway's own on the control host, beside the
tunnel's to a GPU node (``phastform-engine.sock``), and the servers' own on that node."""

from __future__ import annotations

import os
from ipaddress import ip_address
from typing import Any

import httpx

UNIX = "unix:"


def socket_path(address: str) -> str | None:
    """The socket of a ``unix:`` address, or None for an ``http://`` one; a ValueError for any other."""
    if address.startswith(UNIX):
        path = address.removeprefix(UNIX)
        if not path.startswith("/") or path.startswith("//"):
            raise ValueError(f"{address!r}: a unix: address names an absolute socket path")
        return path
    if not address.startswith("http://"):
        raise ValueError(f"{address!r}: expected http://host:port, or unix: and a socket path")
    return None


def runtime_socket(name: str) -> str:
    """The address of the deployment's socket ``name`` for this user."""
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return f"{UNIX}{runtime}/flatshare/{name}"


def _tcp_options(address: str, options: dict[str, Any]) -> dict[str, Any]:
    """``options``, without the system's proxy for a server on this machine: on macOS HTTPX finds one even when no
    proxy variable is set."""
    host = httpx.URL(address).host
    try:
        local = ip_address(host).is_loopback
    except ValueError:
        local = host.rstrip(".") == "localhost"
    if local:
        options.setdefault("trust_env", False)
    return options


def client(address: str, **options: Any) -> httpx.Client:
    """An HTTP client of the server at ``address``, whose requests take paths from the server's root."""
    path = socket_path(address)
    if path is None:
        return httpx.Client(base_url=address, **_tcp_options(address, options))
    transport = httpx.HTTPTransport(uds=path)
    return httpx.Client(transport=transport, base_url="http://localhost", **options)


def async_client(address: str, **options: Any) -> httpx.AsyncClient:
    """The same as :func:`client`, asynchronous. ``limits`` hold for a socket too."""
    path = socket_path(address)
    if path is None:
        return httpx.AsyncClient(base_url=address, **_tcp_options(address, options))
    limits = {"limits": options.pop("limits")} if "limits" in options else {}
    transport = httpx.AsyncHTTPTransport(uds=path, **limits)
    return httpx.AsyncClient(transport=transport, base_url="http://localhost", **options)


def fetch(address: str, timeout: float = 10.0) -> str:
    """The ``/metrics`` of the server at ``address``."""
    with client(address, timeout=timeout) as http:
        response = http.get("/metrics")
        response.raise_for_status()
        return response.text
