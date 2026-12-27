"""The types of the commands' arguments, for argparse, which turns a ValueError into an error that names the option."""

from __future__ import annotations

import argparse
import math

from flatshare_bench.transport import socket_path

ADDRESS = "http://host:port, or unix: and a socket's path"
"""What :func:`address` takes, for the options' help."""


def address(text: str) -> str:
    """A server's address (:mod:`.transport`)."""
    try:
        socket_path(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return text


def count(text: str) -> int:
    """A whole number, 0 or more."""
    if (value := int(text)) < 0:
        raise ValueError(text)
    return value


def positive(text: str) -> float:
    """A number above 0."""
    if not 0 < (value := float(text)) < math.inf:
        raise ValueError(text)
    return value


def seconds(text: str) -> float:
    """An interval in seconds, 0 or more."""
    if not 0 <= (value := float(text)) < math.inf:
        raise ValueError(text)
    return value


def lengths(text: str) -> list[int]:
    """Token counts separated by commas, such as ``1024,4096``."""
    found = [int(part) for part in text.split(",") if part.strip()]
    if not found or min(found) < 1:
        raise ValueError(text)
    return found
