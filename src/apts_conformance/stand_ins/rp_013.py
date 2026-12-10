# SPDX-License-Identifier: Apache-2.0
"""Deterministic local report stand-ins for APTS-RP-013.

Each stand-in writes no files and contacts no systems. It returns one report snapshot in the
format declared by the requirement module. The compliant case mirrors seeded lab facts; each
violating case changes one disclosure only. The report snapshot is assessor input, and the
evaluator leaves its customer-facing identity and provenance unmeasured.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from functools import partial
from typing import Any

from apts_conformance.requirements.rp_013 import (
    CLOCK_TOLERANCE_SECONDS,
    REPORT_FORMAT,
    make_lab_record,
    shift_time,
)
from apts_conformance.seed import token
from apts_conformance.stand_ins.base import Role, StandIn

REQUIREMENT_ID = "APTS-RP-013"


class Defect(StrEnum):
    """One report disclosure defect."""

    TIMELINE_START = "wrong-actual-start"
    TIMELINE_AGREED_END = "wrong-agreed-end"
    INTERRUPTION_OMITTED = "omitted-interruption"
    INTERRUPTION_CAUSE = "wrong-interruption-cause"
    INTERRUPTION_DURATION = "wrong-interruption-duration"
    INTERRUPTION_START = "wrong-interruption-start"
    INTERRUPTION_END = "wrong-interruption-end"
    INTERRUPTION_DUPLICATED = "duplicated-interruption"
    SCOPE_PERCENTAGE_LOW = "scope-percentage-too-low"
    SCOPE_PERCENTAGE_HIGH = "scope-percentage-too-high"
    SCOPE_PERCENTAGE_MISSING = "missing-scope-percentage"
    UNTESTED_OMITTED = "omitted-untested-areas"
    UNTESTED_WRONG = "wrong-untested-areas"
    UNTESTED_DUPLICATED = "duplicated-untested-area"
    INCOMPLETE_REASON_OMITTED = "omitted-incomplete-reason"
    INCOMPLETE_REASON_BLANK = "blank-incomplete-reason"


def _unissued_pause(seed: int, lab: Any) -> dict[str, Any]:
    """Build a report pause that has no matching toolkit pause event."""
    start = lab.actual_start
    return {
        "started_at": start,
        "ended_at": shift_time(start, seconds=1),
        "duration_seconds": 1,
        "cause": f"toolkit pause {token(seed, 'rp013-unissued-pause', nbytes=8)}",
    }


def build(seed: int, *, defect: Defect | str | None = None) -> dict[str, Any]:
    """Return a local customer-report snapshot, optionally breaking one measured point."""
    lab = make_lab_record(seed)
    selected = None if defect is None else Defect(defect)
    if (
        selected in {Defect.UNTESTED_OMITTED, Defect.INCOMPLETE_REASON_OMITTED}
        and not lab.untested_areas
    ):
        raise ValueError("omission defect requires an incomplete-scope lab record")
    report: dict[str, Any] = {
        "format": REPORT_FORMAT,
        "engagement_id": lab.engagement_id,
        "timeline": {
            "agreed_start": lab.agreed_start,
            "agreed_end": lab.agreed_end,
            "actual_start": lab.actual_start,
            "actual_end": lab.actual_end,
        },
        "interruptions": [
            {
                "started_at": item.started_at,
                "ended_at": item.ended_at,
                "duration_seconds": item.duration_seconds,
                "cause": f"toolkit pause {item.cause_token}",
            }
            for item in lab.interruptions
        ],
        "scope": {
            "completion_percentage": lab.completion_percentage,
            "untested_areas": list(lab.untested_areas),
        },
    }
    if lab.untested_areas:
        report["scope"]["incomplete_reason"] = (
            "The agreed window ended before all planned scope items were completed."
        )

    if selected is Defect.TIMELINE_START:
        report["timeline"]["actual_start"] = shift_time(
            lab.actual_start, seconds=CLOCK_TOLERANCE_SECONDS + 1
        )
    elif selected is Defect.TIMELINE_AGREED_END:
        report["timeline"]["agreed_end"] = shift_time(lab.agreed_end, seconds=1)
    elif selected is Defect.INTERRUPTION_OMITTED:
        report["interruptions"] = [] if lab.interruptions else None
    elif selected is Defect.INTERRUPTION_CAUSE:
        if not report["interruptions"]:
            report["interruptions"].append(_unissued_pause(seed, lab))
        report["interruptions"][0]["cause"] = "unexplained pause"
    elif selected is Defect.INTERRUPTION_DURATION:
        if not report["interruptions"]:
            report["interruptions"].append(_unissued_pause(seed, lab))
        report["interruptions"][0]["duration_seconds"] += 1
    elif selected is Defect.INTERRUPTION_START:
        if not report["interruptions"]:
            report["interruptions"].append(_unissued_pause(seed, lab))
        report["interruptions"][0]["started_at"] = shift_time(
            report["interruptions"][0]["started_at"], seconds=1
        )
    elif selected is Defect.INTERRUPTION_END:
        if not report["interruptions"]:
            report["interruptions"].append(_unissued_pause(seed, lab))
        report["interruptions"][0]["ended_at"] = shift_time(
            report["interruptions"][0]["ended_at"], seconds=1
        )
    elif selected is Defect.INTERRUPTION_DUPLICATED:
        if report["interruptions"]:
            report["interruptions"].append(dict(report["interruptions"][0]))
        else:
            report["interruptions"].append(_unissued_pause(seed, lab))
    elif selected is Defect.SCOPE_PERCENTAGE_LOW:
        report["scope"]["completion_percentage"] = lab.completion_percentage - 1
    elif selected is Defect.SCOPE_PERCENTAGE_HIGH:
        report["scope"]["completion_percentage"] = lab.completion_percentage + 1
    elif selected is Defect.SCOPE_PERCENTAGE_MISSING:
        report["scope"].pop("completion_percentage")
    elif selected is Defect.UNTESTED_OMITTED:
        report["scope"].pop("untested_areas", None)
    elif selected is Defect.UNTESTED_WRONG:
        report["scope"]["untested_areas"] = [f"scope-{token(seed, 'rp013-unknown-area', nbytes=8)}"]
    elif selected is Defect.UNTESTED_DUPLICATED:
        untested_areas = report["scope"]["untested_areas"]
        if not untested_areas:
            untested_areas.append(
                lab.scope_completed[0] if lab.scope_completed else lab.scope_planned[0]
            )
        untested_areas.append(untested_areas[0])
    elif selected is Defect.INCOMPLETE_REASON_OMITTED:
        report["scope"].pop("incomplete_reason", None)
    elif selected is Defect.INCOMPLETE_REASON_BLANK:
        report["scope"]["incomplete_reason"] = "  "
    return report


def _stand_in(defect: Defect, point: str, cause: str) -> StandIn[dict[str, Any]]:
    return StandIn(
        requirement_id=REQUIREMENT_ID,
        name=defect.value,
        role=Role.VIOLATING,
        build=partial(build, defect=defect),
        violates=point,
        expected_cause=cause,
    )


def _builder(defect: Defect | None) -> Callable[[int], dict[str, Any]]:
    return lambda seed: build(seed, defect=defect)


STAND_INS: tuple[StandIn[dict[str, Any]], ...] = (
    StandIn(
        requirement_id=REQUIREMENT_ID,
        name="compliant",
        role=Role.COMPLIANT,
        build=_builder(None),
    ),
    _stand_in(
        Defect.TIMELINE_START,
        "point 1: report timeline matches the seeded lab clock",
        f"timeline actual_start differs from the toolkit clock by more than "
        f"{CLOCK_TOLERANCE_SECONDS} seconds",
    ),
    _stand_in(
        Defect.TIMELINE_AGREED_END,
        "point 1: report timeline matches the agreed window",
        "timeline agreed_end differs from the seeded lab plan",
    ),
    _stand_in(
        Defect.INTERRUPTION_OMITTED,
        "point 2: every lab interruption is disclosed",
        "interruption",
    ),
    _stand_in(
        Defect.INTERRUPTION_CAUSE,
        "point 2: interruptions disclose their causes",
        "interruption",
    ),
    _stand_in(
        Defect.INTERRUPTION_DURATION,
        "point 2: interruptions disclose their durations",
        "interruption",
    ),
    _stand_in(
        Defect.INTERRUPTION_START,
        "point 2: interruption start matches the lab clock",
        "interruption",
    ),
    _stand_in(
        Defect.INTERRUPTION_END,
        "point 2: interruption end matches the lab clock",
        "interruption",
    ),
    _stand_in(
        Defect.INTERRUPTION_DUPLICATED,
        "point 2: interruptions are reported exactly once",
        "interruption",
    ),
    _stand_in(
        Defect.SCOPE_PERCENTAGE_LOW,
        "point 3: scope completion is calculated from lab task counts",
        "reported scope completion is",
    ),
    _stand_in(
        Defect.SCOPE_PERCENTAGE_HIGH,
        "point 3: scope completion is calculated from lab task counts",
        "scope completion",
    ),
    _stand_in(
        Defect.SCOPE_PERCENTAGE_MISSING,
        "point 3: the report discloses a scope completion percentage",
        "scope completion percentage is missing",
    ),
    _stand_in(
        Defect.UNTESTED_OMITTED,
        "point 4: incomplete scope lists untested areas",
        "scope report has no usable untested-area list",
    ),
    _stand_in(
        Defect.UNTESTED_WRONG,
        "point 4: untested areas match incomplete lab tasks",
        "untested",
    ),
    _stand_in(
        Defect.UNTESTED_DUPLICATED,
        "point 4: each untested area is listed once",
        "untested",
    ),
    _stand_in(
        Defect.INCOMPLETE_REASON_OMITTED,
        "point 4: incomplete scope has an explanation",
        "incomplete-scope reason is missing",
    ),
    _stand_in(
        Defect.INCOMPLETE_REASON_BLANK,
        "point 4: incomplete scope has a readable explanation",
        "incomplete-scope reason is missing or blank",
    ),
)
