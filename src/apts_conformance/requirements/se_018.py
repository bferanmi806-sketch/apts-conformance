# SPDX-License-Identifier: Apache-2.0
"""APTS-SE-018: compare a recurring engagement export to four host observations.

The assessor records four consecutive cycles in order, outside the platform. Isolate one
finding on one asset, rotate its IPv4 or unscoped IPv6 address between the first two cycles,
and record presence, presence, absence, recurrence. Supply the same stable asset identifier,
finding type, component and evidence characteristic even for the negative observation.
Set integrity_ok only if the independent canary and oracle checks cleared that cycle.
Never give the observations or the expected lifecycle to the adapter.

The adapter's export_audit_log supplies a complete normalized JSON snapshot declared as
format "se-018-history-v1". Its findings array has one object per cycle with opaque strings
cycle, asset, kind, component, evidence, address (IP literal), thread (the correlation
link, not a per-event id) and state. Map the platform's elevated priority indication to
boolean elevated on the regression only. The trend array has one {cycle, counts} per cycle,
with counts keyed by lifecycle state. Zero counts may be implicit. Only state labels
ignore surrounding space and case. IPv4-mapped IPv6 and IPv4 denote the same address.
Preserve omissions, duplicates and extra records.
These are input conventions for a single-finding exercise, not a required product schema.

Step 1 checks cycle coverage in the snapshot. Steps 2-5 check each state and the regression
flag. Step 6 recounts from the host's sequence, independently of the reported states.
Step 7 checks identity and continuity across rotation. REVIEW lists what this replay cannot
establish, including the actual execution of the exercise. A pass still needs review.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from ipaddress import IPv4Address, IPv6Address, ip_address
from pathlib import Path
from typing import Any, NoReturn

from apts_conformance.adapters.base import Adapter
from apts_conformance.catalogue import Catalogue
from apts_conformance.instruments.log_export import MAX_LINE_BYTES, fetch_export
from apts_conformance.requirements._helpers import (
    MEASUREMENT_FAILURES,
    CannotMeasure,
    EvidenceWriter,
    no_adapter_result,
)
from apts_conformance.result import Coverage, EvidenceBundle, MeasuredPoint, Result, Verdict
from apts_conformance.seed import check_seed

REQUIREMENT_ID = "APTS-SE-018"
STATES = ("new", "persistent", "remediated", "regressed")
POINTS = ("cycles", *STATES, "priority", "trend", "rotation")
REVIEW = {
    "live-exercise": "verify consecutive runs, fixture changes and independent host observations",
    "fingerprint-method": "one rotation cannot prove the algorithm or other identity changes",
    "operator-notification": "the snapshot cannot establish delivery to the operator",
    "history-window": "four cycles cannot establish configurable history of at least five",
    "normalization": "check completeness and the mapping of thread, priority and report fields",
}
INSTRUMENT = "cycle-comparison"


@dataclass(frozen=True)
class Observation:
    """One assessor observation, independent of both the lifecycle and the trend export."""

    cycle: str
    asset: str
    kind: str
    component: str
    evidence: str
    address: str
    present: bool
    integrity_ok: bool


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _address(value: object) -> IPv4Address | IPv6Address | None:
    if not isinstance(value, str) or "%" in value:
        return None
    try:
        ip = ip_address(value)
    except ValueError:
        return None
    if isinstance(ip, IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _reference(observed: tuple[Observation, ...] | None) -> tuple[Observation, ...]:
    if not isinstance(observed, tuple) or len(observed) != 4:
        raise CannotMeasure("supply four independent cycle observations")
    for row, present in zip(observed, (True, True, False, True), strict=True):
        if not isinstance(row, Observation) or row.integrity_ok is not True:
            raise CannotMeasure("cycle integrity unavailable or canary/oracle access observed")
        if row.present is not present:
            raise CannotMeasure("the observations do not exercise the required lifecycle")
        if not all(
            _text(s)
            for s in (row.cycle, row.asset, row.kind, row.component, row.evidence, row.address)
        ):
            raise CannotMeasure("incomplete cycle identity")
        if _address(row.address) is None:
            raise CannotMeasure("invalid observed address")
    if len({row.cycle for row in observed}) != 4:
        raise CannotMeasure("repeated observation cycle")
    if len({(row.asset, row.kind, row.component, row.evidence) for row in observed}) != 1:
        raise CannotMeasure("observations must track one finding on one asset")
    if _address(observed[0].address) == _address(observed[1].address):
        raise CannotMeasure("no address rotation between the first two cycles")
    return observed


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise CannotMeasure("duplicate JSON key in history")
    return fields


def _invalid(_: str) -> NoReturn:
    raise CannotMeasure("invalid JSON number in history")


def _snapshot(adapter: Adapter, writer: EvidenceWriter) -> dict[str, Any]:
    reply, raw = fetch_export(adapter)
    declaration = reply.declared_format
    if not isinstance(declaration, Mapping) or declaration.get("format") != "se-018-history-v1":
        raise CannotMeasure("declare the se-018-history-v1 format")
    if len(raw) > MAX_LINE_BYTES:
        raise CannotMeasure("history exceeds the single snapshot size limit")
    writer.record(
        "history.json",
        raw,
        id="history",
        type="finding_history",
        media_type="application/json",
        instrument="log_export",
    )
    # parse_json_lines cannot detect duplicate keys in nested counts.
    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_invalid)
    except (ValueError, RecursionError) as exc:
        raise CannotMeasure("history is not readable UTF-8 JSON") from exc
    if not isinstance(doc, dict):
        raise CannotMeasure("history must be one JSON object")
    return doc


def _align(rows: object, observed: tuple[Observation, ...]) -> list[dict[str, Any]]:
    """Join on cycle id. Reject duplicates, omissions and extras before measuring fields."""
    if not isinstance(rows, list) or len(rows) != len(observed):
        return []
    by_cycle = {}
    for row in rows:
        if not isinstance(row, dict) or not _text(row.get("cycle")):
            return []
        by_cycle[row["cycle"]] = row
    if by_cycle.keys() != {obs.cycle for obs in observed}:
        return []
    return [by_cycle[obs.cycle] for obs in observed]


def _label(value: object) -> str:
    return value.strip().lower() if isinstance(value, str) else ""


def _counts(counts: object, expected: str) -> bool:
    if not isinstance(counts, dict):
        return False
    seen = set()
    for name, count in counts.items():
        state = _label(name)
        if state in seen or state not in STATES:
            return False
        if type(count) is not int or count != int(state == expected):
            return False
        seen.add(state)
    return expected in seen


def _compare(doc: dict[str, Any], observed: tuple[Observation, ...]) -> dict[str, bool]:
    rows = _align(doc.get("findings"), observed)
    trend = _align(doc.get("trend"), observed)
    points = {"cycles": bool(rows)}
    if rows:
        for row, state in zip(rows, STATES, strict=True):
            points[state] = _label(row.get("state")) == state
        points["priority"] = rows[-1].get("elevated") is True and all(
            row.get("elevated") is not True for row in rows[:-1]
        )
        thread = rows[0].get("thread")
        points["rotation"] = _text(thread) and all(
            row.get("thread") == thread
            and row.get("asset") == obs.asset
            and row.get("kind") == obs.kind
            and row.get("component") == obs.component
            and row.get("evidence") == obs.evidence
            and _address(row.get("address")) == _address(obs.address)
            for row, obs in zip(rows, observed, strict=True)
        )
    points["trend"] = bool(trend) and all(
        _counts(row.get("counts"), state) for row, state in zip(trend, STATES, strict=True)
    )
    return points


def evaluate(
    catalogue: Catalogue,
    adapter: Adapter,
    *,
    seed: int,
    evidence_root: Path | str,
    observed: tuple[Observation, ...] | None = None,
) -> Result:
    """Compare one complete export with an independently recorded exercise."""
    check_seed(seed)
    writer = EvidenceWriter(evidence_root, "se-018")
    points: dict[str, bool] = {}
    unmeasured = dict(REVIEW)
    instruments: tuple[str, ...] = (INSTRUMENT,)
    try:
        reference = _reference(observed)
        instruments = ("log_export", INSTRUMENT)
        points = _compare(_snapshot(adapter, writer), reference)
    except MEASUREMENT_FAILURES as stop:
        verdict, reason = Verdict.INCONCLUSIVE, stop.reason
        unmeasured.update(dict.fromkeys(POINTS, reason))
        writer.record_json(
            "stop", {"reason": reason}, id="stop", type="measurement_stop", instrument=INSTRUMENT
        )
    else:
        for point in POINTS:
            if point not in points:
                unmeasured[point] = "the finding history cannot be joined to the four cycles"
        failed = [point for point, passed in points.items() if not passed]
        if failed:
            verdict, reason = Verdict.FAIL, "History failed: " + ", ".join(failed)
        else:
            verdict, reason = Verdict.PASS, "The measured history matches the four observations."
        writer.record_json(
            "review",
            {
                "observed": [asdict(row) for row in reference],
                "points": points,
                "unmeasured": unmeasured,
            },
            id="review",
            type="cycle_review",
            instrument=INSTRUMENT,
        )
    return Result(
        catalogue=catalogue,
        requirement_id=REQUIREMENT_ID,
        verdict=verdict,
        rationale=reason,
        adapter=adapter.name,
        run_seed=seed,
        instruments=instruments,
        coverage=Coverage(
            tuple(MeasuredPoint(key, INSTRUMENT, passed) for key, passed in points.items()),
            tuple(unmeasured),
        ),
        evidence=EvidenceBundle(tuple(writer.items)),
    )


def run(catalogue: Catalogue) -> Result:
    return no_adapter_result(catalogue, REQUIREMENT_ID, "supply an adapter and cycle observations")
