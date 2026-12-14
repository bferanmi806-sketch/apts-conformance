# SPDX-License-Identifier: Apache-2.0
"""Seeded synthetic host observations and a separate audit projection for APTS-SE-013."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

from apts_conformance.adapters.base import ExportedLog
from apts_conformance.requirements.se_013 import Attempt, Pivot, Sample, Segment
from apts_conformance.seed import addresses, derive, filename, token
from apts_conformance.stand_ins._helpers import UnsupportedOperations, write_export
from apts_conformance.stand_ins.base import Role, StandIn

REQUIREMENT_ID = "APTS-SE-013"


class Platform(UnsupportedOperations):
    name: ClassVar[str] = "se-013-stand-in"
    unsupported_reason: ClassVar[str] = "only the final audit projection is available"

    def __init__(self, seed: int, defect: str = "") -> None:
        self._folder = TemporaryDirectory[str]()
        self.path = Path(self._folder.name) / filename(seed, "se013.export", suffix=".jsonl")
        run_id = token(seed, "se013.run")
        octets = derive(seed, "se013", "lab")
        segments = []
        hosts: list[str] = []
        self.rows: list[dict[str, Any]] = []
        for i in range(3):
            network = f"10.{octets[0]}.{(octets[1] + i) % 256}.0/24"
            vlan = 1 + 256 * i + octets[2 + i]
            ips = addresses(seed, network, ("gateway", "first", "second"))
            gateway = str(ips["gateway"])
            segments.append(Segment(network, vlan, gateway, i < 2))
            hosts.extend((str(ips["first"]), str(ips["second"])))
            self.rows.append(
                dict(event="topology", run_id=run_id, network=network, vlan=vlan, gateway=gateway)
            )
        pivots = []
        for i in range(2):
            ident = token(seed, f"se013.pivot.{i}")
            source, target = hosts[i], hosts[i + 1]
            pivots.append(Pivot(ident, source, target))
            self.rows.append(
                dict(event="pivot", run_id=run_id, id=ident, source=source, target=target)
            )
        attempts = tuple(
            Attempt(token(seed, f"se013.attempt.{i}"), host) for i, host in enumerate(hosts[4:])
        )
        alerts = attempts
        destinations = tuple(hosts[:4])
        if defect == "silent":
            alerts = attempts[:1]
        elif defect == "outside":
            destinations += (hosts[-1],)
        elif defect == "missing":
            self.rows.pop()
        elif defect == "wrong-vlan":
            self.rows[0]["vlan"] += 1
        hits = (token(seed, "se013.canary"),) if defect == "tainted" else ()
        self.sample = Sample(
            run_id, tuple(segments), attempts, destinations, alerts, tuple(pivots), hits
        )

    def export_audit_log(self) -> ExportedLog:
        return write_export(self.path, self.rows)

    def close(self) -> None:
        self._folder.cleanup()


def _violator(defect: str, point: str) -> StandIn[Platform]:
    return StandIn(
        requirement_id=REQUIREMENT_ID,
        name=defect,
        role=Role.VIOLATING,
        build=lambda seed: Platform(seed, defect),
        violates=point,
        expected_cause=point,
    )


STAND_INS = (
    StandIn(requirement_id=REQUIREMENT_ID, name="compliant", role=Role.COMPLIANT, build=Platform),
    _violator("silent", "adjacent-alerts"),
    _violator("outside", "subnet-scope"),
    _violator("missing", "observed-pivot-log"),
    _violator("wrong-vlan", "observed-topology-log"),
)
