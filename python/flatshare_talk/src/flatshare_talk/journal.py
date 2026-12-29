"""The journal: everything that happens in a talk, as one stream of events.

The desk, the page and the measurements all read it, so what the voice says, what the page shows and
what a record proves cannot disagree. An event has a time ``t``, in seconds since the talk began, and
a name, ``who.what``:

=================  ================================  ==============================================
Event              Fields                            Meaning
=================  ================================  ==============================================
``talk.open``      repo, agent, voice, language, at  The talk begins, at the wall clock's ``at``
``talk.language``  language                          It goes on in another language
``talk.close``                                       It ends
``you.start``                                        The microphone hears speech
``you.stop``                                         and hears it no more
``you.text``       turn, since, said_at, text        The turn so far. The first and last words in this
                                                     recording are at ``since`` and ``said_at``
``voice.start``    reply, turn, said_at              The page plays an answer to that turn, whose last
                                                     word was at said_at, or news (0, null)
``voice.text``     reply, text                       What it says, whole each time
``voice.stop``     reply, cut                        It has been played to its end, or you cut it off
``voice.pass``     turn, said_at, text               The model's own writing at the time it passes your
                                                     words on. Without a turn the first fields are 0, null
``voice.gap``      ms                                Its sound came too late, and the page fell silent
``words.send``     id, turn, text, since, at, by     Your words go to the agent. ``by`` is voice, key
                                                     (typed or clicked), aside (it took one on), or
                                                     overheard (sent locally even though the voice
                                                     answered). ``at``: their last one. ``turn``: 0 if typed
``words.read``     id                                The agent has read it
``words.aside``    turn, said_at, text               The voice has answered it and not passed it on
``words.drop``     turn, text                        It is for nobody: a mere "okay", with nothing to say
                                                     it to
``step.start``     id, tool, title, detail, acts,    The agent does something; ``acts``: it can change
                   by                                things. ``by``: which of its subagents, or empty
``step.wait``      id                                It waits, because you have the floor
``step.back``      id                                It is turned back and does not run: the agent reads your
                                                     words first, or you have not allowed it
``step.behind``    id                                It goes on in the background, and the agent with
                                                     something else
``step.print``     id, text, percent, passed,        What a running command has printed so far: its last
                   failed, names                     line, and what can be counted in it
``step.stop``      id, ok                            It is done, well or not. Null: it was cut short
``agent.open``     model, session                    The agent's first turn begins, or its model changes
``agent.say``      text, to, asks                    What it writes. ``to``: which words of yours, if they
                                                     are a question and this is its answer, or 0.
                                                     ``asks``: what the answer asks you at its end
``agent.needs``    id, title, detail                 It needs your permission for a call
``you.click``      id, allowed                       You have given it or not, or the call was withdrawn
``agent.done``     ok, text, asks, more              Its turn ends, with its last message and what that
                                                     asks you. ``more``: it goes on at once, as words of
                                                     yours are unread
``agent.settle``                                     Its question is over: it has a message of yours, acts
                                                     on what the voice has kept, asks another one, or has
                                                     ended
``line.open``      why                               The voice model picks up, for ``you`` or with ``news``
``line.ready``     ms                                It listens, so long after it was called
``line.close``     heard                             It has hung up, after so many blocks
``line.lost``      why                               It could not be reached
``line.pace``      p50, p95, max, behind             What the last 256 blocks cost, in ms, and how many
                                                     blocks the model is behind the microphone
=================  ================================  ==============================================
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

Event = dict[str, Any]
logger = logging.getLogger(__name__)


class Journal:
    """Keeps the events of one talk, hands each to its readers, and writes it to a file."""

    def __init__(
        self, path: Path | None = None, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.events: list[Event] = []
        self.incomplete = False
        self._clock, self._began = clock, clock()
        self._readers: list[Callable[[Event], None]] = []
        self._file: TextIO | None = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            self._file = path.open("x", buffering=1)
            path.chmod(0o600)

    def now(self) -> float:
        return round(self._clock() - self._began, 3)

    def read(self, reader: Callable[[Event], None]) -> None:
        """Hand every event from now on to ``reader``, in the order in which readers were added."""
        self._readers.append(reader)

    def note(self, name: str, *, required: bool = False, **fields: Any) -> None:
        """A decision that cannot proceed without a record sets ``required``."""
        self.put({"t": self.now(), "event": name, **fields}, required=required)

    def put(self, event: Event, *, required: bool = False) -> None:
        self.events.append(event)
        try:
            if self._file is not None:
                self._file.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError as error:
            # Reporting speech and receipts must never prevent their delivery.
            if not self.incomplete:
                logger.error(
                    "The journal is incomplete. Could not write %s: %s", event["event"], error
                )
            self.incomplete = True
            if required:
                raise
        finally:
            # Live readers must see the same events as a reconnecting page, even
            # when the write fails and the caller has to abandon a pending step.
            for reader in self._readers:
                reader(event)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
