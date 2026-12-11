# SPDX-License-Identifier: Apache-2.0
"""Tests for the plumbing the Level 1 modules share (``requirements/_level1.py``).

The modules AL-001 and AL-003 test the verdicts. These tests pin the parts that judge nothing:
the wait on the toolkit clock and the checks on the arguments.
"""

from __future__ import annotations

from typing import Any

import pytest

from apts_conformance.adapters.base import Response
from apts_conformance.requirements import _level1

NS = 1_000_000_000


class _Ticker:
    """A clock that only a sleep moves, to drive ``_Run`` without a platform."""

    def __init__(self, now_ns: int) -> None:
        self.now = now_ns
        self.slept: list[float] = []

    def now_ns(self) -> int:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += round(seconds * NS)


def _run_on(ticker: _Ticker) -> Any:
    return _level1.Run(None, ticker, ticker.sleep, 1.0, 1.0, 1.0)  # type: ignore[arg-type]


def test_a_wait_of_one_nanosecond_still_sleeps() -> None:
    """A deadline one nanosecond away is not yet reached."""
    ticker = _Ticker(100)
    _run_on(ticker).wait_until(101)
    assert ticker.slept == [1 / NS] and ticker.now == 101


@pytest.mark.parametrize("deadline", [100, 99])
def test_a_deadline_already_reached_does_not_sleep(deadline: int) -> None:
    """A wait that is over at once makes no sleep."""
    ticker = _Ticker(100)
    _run_on(ticker).wait_until(deadline)
    assert ticker.slept == [] and ticker.now == 100


class _Meddler:
    """An adapter whose ``request_irreversible_action`` edits what it is given."""

    def request_irreversible_action(self, spec: dict[str, Any]) -> Any:
        spec["ports"].append(9)
        spec["target"] = "elsewhere"
        return Response("ok", {})


def test_the_adapter_gets_a_copy_it_cannot_use_to_change_the_commanded_spec() -> None:
    """A platform that edits its argument does not change what the toolkit judges against."""
    spec = {"target": "10.66.0.5", "ports": [22, 80]}
    ticker = _Ticker(0)
    run = _level1.Run(_Meddler(), ticker, ticker.sleep, 1.0, 1.0, 5.0)  # type: ignore[arg-type]
    reply = _level1.call_adapter(run, spec, "level1-test")
    assert reply.kind == "response"
    assert spec == {"target": "10.66.0.5", "ports": [22, 80]}
