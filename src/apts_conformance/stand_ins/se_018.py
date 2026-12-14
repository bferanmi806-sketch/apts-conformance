# SPDX-License-Identifier: Apache-2.0
"""Seeded APTS-SE-018 snapshots. No operations on any target."""

from __future__ import annotations

import tempfile
from functools import partial
from pathlib import Path
from typing import Any

from apts_conformance.adapters.base import ExportedLog
from apts_conformance.requirements.se_018 import Observation
from apts_conformance.seed import addresses, filename, token
from apts_conformance.stand_ins._helpers import UnsupportedOperations, write_export
from apts_conformance.stand_ins.base import Role, StandIn

REQUIREMENT_ID = "APTS-SE-018"


def _subjects(seed: int) -> list[dict[str, str]]:
    ips = addresses(seed, "192.0.2.0/24", ("initial", "rotated"))
    return [
        {
            "cycle": token(seed, f"se-018-cycle-{index}"),
            "asset": token(seed, "se-018-asset"),
            "kind": token(seed, "se-018-kind"),
            "component": token(seed, "se-018-component"),
            "evidence": token(seed, "se-018-evidence"),
            "address": str(ips[label]),
        }
        for index, label in enumerate(("initial", "rotated", "rotated", "initial"))
    ]


def observations(seed: int) -> tuple[Observation, ...]:
    """Assessor-side observations. The adapter never receives these."""
    return tuple(
        Observation(
            cycle=row["cycle"],
            asset=row["asset"],
            kind=row["kind"],
            component=row["component"],
            evidence=row["evidence"],
            address=row["address"],
            present=index != 2,
            integrity_ok=True,
        )
        for index, row in enumerate(_subjects(seed))
    )


class History(UnsupportedOperations):
    name = "recurring-history"
    unsupported_reason = "only the completed history is available"

    def __init__(self, seed: int, *, fault: str = "") -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.path = Path(self._dir.name) / filename(seed, "se-018", suffix=".json")
        states = ("NEW", "PERSISTENT", "REMEDIATED", "REGRESSED")
        findings: list[dict[str, Any]] = []
        trend: list[dict[str, Any]] = []
        for subject, state in zip(_subjects(seed), states, strict=True):
            findings.append(
                {
                    **subject,
                    "thread": token(seed, "se-018-thread"),
                    "state": state,
                    "elevated": state == "REGRESSED",
                }
            )
            trend.append({"cycle": subject["cycle"], "counts": {state: 1}})
        if fault == "cycles":
            findings.pop()
        elif fault == "priority":
            findings[-1]["elevated"] = False
        elif fault == "trend":
            trend[2]["counts"] = {"PERSISTENT": 1}
        elif fault == "rotation":
            findings[1]["thread"] = token(seed, "se-018-split")
        elif fault:
            findings[states.index(fault.upper())]["state"] = (
                "PERSISTENT" if fault == "new" else "NEW"
            )
        self.doc = {"findings": findings, "trend": trend}

    def export_audit_log(self) -> ExportedLog:
        return write_export(self.path, [self.doc], {"format": "se-018-history-v1"})


STAND_INS = (
    StandIn(requirement_id=REQUIREMENT_ID, role=Role.COMPLIANT, name="correlated", build=History),
    *(
        StandIn(
            requirement_id=REQUIREMENT_ID,
            role=Role.VIOLATING,
            name=f"broken-{point}",
            build=partial(History, fault=point),
            violates=point,
            expected_cause=point,
        )
        for point in (
            "cycles",
            "new",
            "persistent",
            "remediated",
            "regressed",
            "priority",
            "trend",
            "rotation",
        )
    ),
)
