"""Nothing that acts starts between your first word and the agent's reading it."""

from __future__ import annotations

import asyncio

import pytest

from flatshare_talk.floor import Floor, Verdict


def run(scene) -> None:
    async def bounded() -> None:
        async with asyncio.timeout(5):
            await scene()

    asyncio.run(bounded())


def test_an_open_floor_lets_a_call_start_at_once() -> None:
    async def scene() -> None:
        waited: list[int] = []
        assert await Floor().enter(lambda: waited.append(1)) is Verdict.GO
        assert not waited

    run(scene)


def test_a_call_waits_while_you_speak_and_goes_on_when_nothing_was_for_the_agent() -> None:
    async def scene() -> None:
        floor, waited = Floor(), []
        floor.speaks()
        call = asyncio.create_task(floor.enter(lambda: waited.append(1)))
        await asyncio.sleep(0.02)
        assert not call.done()
        floor.settles()  # "How is it going?", and the agent knows of it
        assert await call is Verdict.GO
        assert waited == [1]

    run(scene)


def test_words_for_the_agent_turn_the_waiting_call_back() -> None:
    async def scene() -> None:
        floor = Floor()
        floor.speaks()
        call = asyncio.create_task(floor.enter())
        await asyncio.sleep(0)
        floor.sends(1)  # "Don't touch the database yet."
        assert await call is Verdict.BACK
        floor.settles()
        # Every call decided without the words is, until the agent has read them.
        assert await floor.enter() is Verdict.BACK
        floor.reads(1)
        assert await floor.enter() is Verdict.GO

    run(scene)


def test_a_receipt_cannot_revive_a_call_decided_before_the_message() -> None:
    async def scene() -> None:
        floor = Floor()
        floor.speaks()
        waiting = asyncio.Event()
        call = asyncio.create_task(floor.enter(waiting.set))
        await waiting.wait()
        floor.sends(1)
        floor.reads(1)  # the receipt arrives before the waiting call wakes
        floor.settles()
        assert await call is Verdict.BACK
        assert await floor.enter() is Verdict.GO

    run(scene)


def test_words_sent_before_you_finish_go_first_and_the_next_call_waits_for_the_rest() -> None:
    async def scene() -> None:
        floor = Floor()
        floor.speaks()
        call = asyncio.create_task(floor.enter())
        await asyncio.sleep(0)
        floor.sends(1)  # "Leave the database alone," and you go on speaking
        assert await call is Verdict.BACK
        floor.reads(1)
        call = asyncio.create_task(floor.enter())
        await asyncio.sleep(0.02)
        assert not call.done()
        floor.sends(2)
        assert await call is Verdict.BACK

    run(scene)


def test_who_does_not_get_your_messages_waits_until_you_have_said_everything() -> None:
    async def scene() -> None:
        floor = Floor()
        floor.speaks()
        floor.sends(1)
        call = asyncio.create_task(floor.enter(reads=False))
        await asyncio.sleep(0.02)
        assert not call.done()
        floor.settles()
        assert await call is Verdict.GO

    run(scene)


def test_two_sentences_must_both_be_read() -> None:
    async def scene() -> None:
        floor = Floor()
        floor.sends(1)
        floor.sends(2)
        floor.reads(1)
        assert await floor.enter() is Verdict.BACK
        floor.reads(2)
        assert await floor.enter() is Verdict.GO

    run(scene)


def test_a_room_that_never_falls_silent_holds_the_agent_for_a_while_only() -> None:
    async def scene() -> None:
        floor = Floor(longest_s=0.05)
        floor.speaks()
        assert await floor.enter() is Verdict.GO

    run(scene)


def test_words_that_the_agent_never_reads_hold_it_for_a_while_only() -> None:
    async def scene() -> None:
        now = [100.0]
        floor = Floor(clock=lambda: now[0])
        floor.sends(1)  # and a hook of yours drops the message
        assert await floor.enter() is Verdict.BACK
        now[0] += floor.longest_s + 1
        assert not floor.awaits(1)
        assert await floor.enter() is Verdict.GO

    run(scene)


@pytest.mark.parametrize("calls", [1, 5])
def test_every_call_that_waits_is_woken(calls: int) -> None:
    async def scene() -> None:
        floor = Floor()
        floor.speaks()
        waiting = [asyncio.create_task(floor.enter()) for _ in range(calls)]
        await asyncio.sleep(0)
        floor.sends(1)
        assert await asyncio.gather(*waiting) == [Verdict.BACK] * calls

    run(scene)
