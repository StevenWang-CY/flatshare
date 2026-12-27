"""The GPU node a call runs on, where the gateway serves several.

The gateway keeps a session on the node that holds its KV cache. The worker asks for a call's node as
the call starts, sends the call's speech to that node's sockets and its language model requests to
the gateway, and gives the place back when the call ends. A gateway without nodes answers 404, and
the call then uses the configured sockets.

When a request fails because the node did, the call is fenced. The reply under way ends, and no
request leaves the worker until the caller speaks again, so nobody hears a second reply on top of
half of the first. At the caller's next speech the worker asks for a node again. The conversation is
in the worker, so the call goes on there with all of it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import httpx2 as httpx
from livekit.agents import AgentSession, UserStateChangedEvent

from .plugins import over
from .protocol import BASE_URL, REALTIME_CLASS, realtime_headers

SESSIONS_URL = f"{BASE_URL}/sessions"
TIMEOUT_S = 1.0
"""The longest the gateway may take to place a call. It answers from memory, in a millisecond."""

NO_NODES = frozenset({404, 405})
"""How a gateway that places no sessions answers."""
NODE_FAILURES = frozenset({"upstream_unavailable", "upstream_timeout", "no_healthy_node"})
"""The gateway's errors that mean the session's node failed: the ``code`` of an answer, or the
``type`` of the event that ends a stream. Its other errors, such as a full gateway's, do not."""
FAILURE_EVENTS = tuple(f'"type":"{kind}"'.encode() for kind in sorted(NODE_FAILURES))
"""The same errors as they appear in a stream, whose events are compact JSON."""

_NODE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_SOCKET = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,122}\.sock")

logger = logging.getLogger(__name__)


class NodeFailed(httpx.TransportError):
    """A request that the worker does not send, because the call has no working node."""


@dataclass(frozen=True)
class Placement:
    """The node a call is on, and that node's speech sockets."""

    node: str
    stt: str
    tts: str


async def admit(gateway: str, session_id: str) -> str | None:
    """Place a call before its job is accepted. Returns why no node takes it, or None when one does,
    which the call then finds again as it starts. A gateway without nodes takes every call."""
    try:
        async with _client(gateway) as client:
            response = await _request_node(client, session_id, "start")
    except httpx.HTTPError as error:
        return f"the gateway did not place the call: {type(error).__name__}: {error}"
    if response.status_code == 200 or response.status_code in NO_NODES:
        return None
    code = _error_code(response.content) or "no code"
    return f"the gateway placed the call nowhere: HTTP {response.status_code}, {code}"


async def end(gateway: str, session_id: str) -> None:
    """Give a call's place back, which frees its line at once. A failure is only logged, because the
    gateway drops an idle session by itself later."""
    try:
        async with _client(gateway) as client:
            response = await client.delete(f"{SESSIONS_URL}/{session_id}")
    except httpx.HTTPError as error:
        why = f"the gateway did not answer ({type(error).__name__}: {error})"
    else:
        if response.status_code == 200 or response.status_code in NO_NODES:
            return
        why = f"HTTP {response.status_code}: {response.text[:200]}"
    logger.warning("the call's placement did not end: %s", why, extra={"session_id": session_id})


class CallBinding:
    """One call's place among the nodes, from its first request to :meth:`aclose`.

    ``stt`` and ``tts`` are the configured sockets. A node's are beside them.
    """

    def __init__(self, session_id: str, gateway: str, stt: str, tts: str) -> None:
        self.session_id = session_id
        self.gateway = gateway
        self.configured = {"stt": stt, "tts": tts}
        self.placement: Placement | None = None
        self.has_nodes = True
        """False once the gateway has answered that it places no sessions."""
        self.fenced = False
        """Whether the node failed and the call has no other yet."""
        self.on_failure: Callable[[], None] = lambda: None
        """Called once a failure, to end the reply under way (:func:`watch`)."""
        self._client = _client(gateway)
        self._placing: asyncio.Future[None] | None = None

    @property
    def node(self) -> str:
        return self.placement.node if self.placement is not None else "unplaced"

    async def place(self, reason: str) -> None:
        """Ask the gateway for the call's node (``reason``: ``start``, ``node_failed`` or
        ``unplaced``), or wait for the request that is under way."""
        await asyncio.shield(self._ask(reason))

    def turn_started(self) -> None:
        """The caller speaks. A call without a working node asks for one, and the turn's
        transcription waits for the answer."""
        if self.has_nodes and (self.fenced or self.placement is None):
            self._ask("node_failed" if self.fenced else "unplaced")

    def _ask(self, reason: str) -> asyncio.Future[None]:
        if self._placing is None or self._placing.done():
            self._placing = asyncio.ensure_future(self._place(reason))
        return self._placing

    async def _place(self, reason: str) -> None:
        context = {"session_id": self.session_id, "reason": reason}
        failed = {"failed_node": self.node} if self.fenced and self.placement is not None else {}
        try:
            response = await _request_node(self._client, self.session_id, reason, **failed)
        except httpx.HTTPError as error:
            why = f"the gateway did not answer ({type(error).__name__}: {error})"
            logger.warning("the call has no node: %s", why, extra=context)
            return
        if response.status_code in NO_NODES:
            self.has_nodes, self.fenced, self.placement = False, False, None
            logger.info("the gateway has no nodes: the configured sockets", extra=context)
            return
        placement = self._read(response)
        if placement is None:
            why = f"HTTP {response.status_code}: {response.text[:200]}"
            logger.warning("the call has no node: %s", why, extra=context)
            return
        moved = self.placement is not None and self.placement.node != placement.node
        self.placement, self.fenced = placement, False
        logger.info("call placed", extra=context | {"node": placement.node, "moved": moved})

    def _read(self, response: httpx.Response) -> Placement | None:
        """The placement in the gateway's answer, or None if it names none for this call."""
        if response.status_code != 200:
            return None
        try:
            answer = response.json()
            if answer.get("session_id", self.session_id) != self.session_id:
                return None
            if not _NODE.fullmatch(answer["node"]):
                return None
            stt, tts = (
                beside(self.configured[server], answer[server]) for server in ("stt", "tts")
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        return Placement(answer["node"], stt, tts)

    def refuse_if_fenced(self) -> None:
        if self.fenced:
            raise NodeFailed(
                f"node {self.node} failed: the call sends nothing until it has another"
            )

    async def socket(self, server: str) -> str:
        """The socket for a request to ``server``, ``stt`` or ``tts``, after any placement under way.
        A call without a node asks for one first."""
        if self._placing is not None and not self._placing.done():
            await asyncio.shield(self._placing)
        self.refuse_if_fenced()
        if self.has_nodes and self.placement is None:
            await self.place("unplaced")
        if not self.has_nodes:
            return self.configured[server]
        if self.placement is None:
            raise NodeFailed("the gateway placed the call on no node")
        return self.placement.stt if server == "stt" else self.placement.tts

    def node_failed(self, origin: str, error: BaseException | str) -> None:
        """A request to ``origin`` (``stt``, ``llm`` or ``tts``) failed because the node did: fence
        the call and end its reply, once a failure."""
        if self.fenced or not self.has_nodes:
            return
        self.fenced = True
        cause = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        context = {"session_id": self.session_id, "node": self.node}
        logger.warning(
            "the call's node failed: its reply ends, and it asks for a node when the caller speaks",
            extra=context | {"origin": origin, "error": cause},
        )
        self.on_failure()

    def transport(self, server: str) -> httpx.AsyncBaseTransport:
        """The transport for the call's ``stt``, ``llm`` or ``tts`` client."""
        return GatewayTransport(self) if server == "llm" else SpeechTransport(self, server)

    async def aclose(self) -> None:
        """The call has ended: give its place back."""
        if self._placing is not None:
            self._placing.cancel()
        await self._client.aclose()
        if self.has_nodes:
            await end(self.gateway, self.session_id)


class SpeechTransport(httpx.AsyncBaseTransport):
    """A call's requests to its ``stt`` or ``tts``, each to the node the call is on by then."""

    def __init__(self, binding: CallBinding, server: str) -> None:
        self.binding = binding
        self.server = server
        self._pools: dict[str, httpx.AsyncHTTPTransport] = {}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = await self.binding.socket(self.server)
        if path not in self._pools:
            self._pools[path] = over(path)
        failed = partial(self.binding.node_failed, self.server)
        return await _send(self._pools[path], request, failed)

    async def aclose(self) -> None:
        for pool in self._pools.values():
            await pool.aclose()


class GatewayTransport(httpx.AsyncBaseTransport):
    """A call's language model requests, which the gateway sends to the session's node."""

    def __init__(self, binding: CallBinding) -> None:
        self.binding = binding
        self._pool = over(binding.gateway)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.binding.refuse_if_fenced()
        failed = partial(self.binding.node_failed, "llm")
        response = await _send(self._pool, request, failed, FAILURE_EVENTS)
        if response.status_code >= 500 and _error_code(await response.aread()) in NODE_FAILURES:
            failed(f"HTTP {response.status_code}: {response.content[:200]!r}")
        return response

    async def aclose(self) -> None:
        await self._pool.aclose()


async def _send(
    pool: httpx.AsyncHTTPTransport,
    request: httpx.Request,
    failed: Callable[[BaseException | str], None],
    failure_events: tuple[bytes, ...] = (),
) -> httpx.Response:
    """Send ``request``. A transport error before or in the response is the node's failure, and so is
    one of ``failure_events`` in it."""
    try:
        response = await pool.handle_async_request(request)
    except httpx.TransportError as error:
        failed(error)
        raise
    response.stream = _Watched(response.stream, failed, failure_events)
    return response


class _Watched(httpx.AsyncByteStream):
    """A response's body as it comes, watched for the node's failure."""

    def __init__(
        self,
        stream: httpx.AsyncByteStream,
        failed: Callable[[BaseException | str], None],
        failure_events: tuple[bytes, ...],
    ) -> None:
        self._stream = stream
        self._failed = failed
        self._events = failure_events

    async def __aiter__(self) -> AsyncIterator[bytes]:
        longest = max(map(len, self._events), default=0)
        seen = b""
        try:
            async for chunk in self._stream:
                if self._events:
                    seen = seen[-longest:] + chunk  # an event may come in two chunks
                    if any(event in seen for event in self._events):
                        self._failed("the gateway's stream ended with an upstream failure")
                yield chunk
        except httpx.TransportError as error:
            self._failed(error)
            raise

    async def aclose(self) -> None:
        await self._stream.aclose()


def watch(session: AgentSession, binding: CallBinding) -> None:
    """Tie ``binding`` to the call's session: a node failure ends the reply, and the caller's next
    speech asks for a node."""
    loop = asyncio.get_running_loop()

    def interrupt() -> None:
        with contextlib.suppress(RuntimeError):  # the session is over, or nothing is being said
            session.interrupt(force=True)

    def user_state_changed(event: UserStateChangedEvent) -> None:
        if event.new_state == "speaking":
            binding.turn_started()

    # The request that failed belongs to the reply, so the reply is ended once it has returned.
    binding.on_failure = lambda: loop.call_soon(interrupt)
    session.on("user_state_changed", user_state_changed)


def beside(configured: str, named: str) -> str:
    """The socket that the gateway names for a node: a file name, or a path or ``unix:`` address in
    the directory of the ``configured`` one. The call's audio goes nowhere else."""
    directory = Path(configured).parent
    path = directory / named.removeprefix("unix:")
    if path.parent != directory or not _SOCKET.fullmatch(path.name):
        raise ValueError(f"{named} is no socket beside {configured}")
    return str(path)


def _client(gateway: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=gateway), timeout=TIMEOUT_S)


async def _request_node(
    client: httpx.AsyncClient, session_id: str, reason: str, **fields: str
) -> httpx.Response:
    """Ask the gateway for the session's node: the one it has, or a new one."""
    body = {"session_id": session_id, "class": REALTIME_CLASS, "reason": reason, **fields}
    return await client.post(SESSIONS_URL, json=body, headers=realtime_headers(session_id))


def _error_code(body: bytes) -> str | None:
    """The ``code`` of an error that the gateway answers with."""
    try:
        return json.loads(body)["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return None
