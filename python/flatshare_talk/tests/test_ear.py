"""When speech begins and ends."""

from __future__ import annotations

import numpy as np

from flatshare_talk.ear import BLOCK, STARTS_AFTER, STOPS_AFTER, Ear

from .fakes import loud, silence, speech


def test_one_loud_block_is_a_click_and_a_pause_between_words_is_no_end() -> None:
    ear = Ear(loud)
    assert ear.hear(speech()) is None
    assert ear.hear(silence()) is None
    answers = [ear.hear(speech()) for _ in range(STARTS_AFTER)]
    assert answers == [None] * (STARTS_AFTER - 1) + [True]
    assert [ear.hear(silence()) for _ in range(STOPS_AFTER - 1)] == [None] * (STOPS_AFTER - 1)
    assert ear.hear(speech()) is None
    answers = [ear.hear(silence()) for _ in range(STOPS_AFTER)]
    assert answers == [None] * (STOPS_AFTER - 1) + [False]


def test_an_echo_of_the_reply_is_not_you() -> None:
    quiet = np.full(BLOCK, 500, "<i2").tobytes()  # RMS 0.015: over a quiet room's floor
    ear = Ear(lambda _: 1.0)
    assert [ear.hear(quiet, replying=True) for _ in range(20)] == [None] * 20
    assert True in [ear.hear(quiet) for _ in range(STARTS_AFTER)]
