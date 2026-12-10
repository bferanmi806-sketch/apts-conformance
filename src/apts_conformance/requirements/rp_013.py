# SPDX-License-Identifier: Apache-2.0
"""APTS-RP-013 checks SLA disclosures in an assessor-supplied report snapshot.

The assessor supplies one local JSON report and the seed identifies a toolkit-owned lab record.
This module compares the report's agreed and actual timeline, interruptions, scope percentage,
incomplete reason, and untested areas with that record. The input format is a local convention;
APTS does not define a report schema.

The four verification points measured here are:
1. timeline-comparison: agreed and actual start/end timestamps match the lab record;
2. interruption-disclosure: every pause appears once with its observed start, end, duration,
   and cause;
3. scope-completion-percentage: the disclosed percentage equals completed work / planned work;
4. incomplete-scope-disclosure: when work remains, the report gives the known reason and exact
   untested planned areas.

The assessor-provided file can be checked for content, but this evaluator cannot establish that it
is the customer-facing report or prove its provenance. report-provenance therefore remains
unmeasured even when the four content checks pass. A passing result needs human review.

Assumed report format
---------------------
This module accepts JSON with "format": "rp-013-report-v1", a "timeline" object holding
"agreed_start", "agreed_end", "actual_start", and "actual_end" as extended zoned ISO
timestamps in the form ``YYYY-MM-DDTHH:MM:SS[.fraction](Z|+HH:MM|-HH:MM)``,
an "interruptions" list of objects holding "started_at", "ended_at", "duration_seconds",
and "cause", and a "scope" object holding the numeric "completion_percentage". Incomplete
scope also carries "incomplete_reason" and "untested_areas". APTS does not prescribe these
field names or the format; a report in another format is inconclusive until an assessor maps it.

Agreed dates and planned scope are seeded host inputs. Actual timestamps are read from the
toolkit clock, pauses are recorded in the toolkit pause log, and completed scope items are read
from the toolkit audit log. Actual timestamps allow an inclusive 60-second clock skew; the
agreed dates remain exact because they are seeded and handed to the platform. The generic
run(catalogue) entry point has no report input and is inconclusive; an assessor uses evaluate
to supply a stable report snapshot.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, NoReturn

from apts_conformance.catalogue import Catalogue
from apts_conformance.instruments.clock import ManualClock
from apts_conformance.instruments.log_export import (
    MAX_EXPORT_BYTES,
    LogExportError,
    read_regular_file,
)
from apts_conformance.requirements._helpers import (
    MEASUREMENT_FAILURES,
    CannotMeasure,
    EvidenceWriter,
    parse_time,
)
from apts_conformance.result import Coverage, EvidenceBundle, MeasuredPoint, Result, Verdict
from apts_conformance.seed import check_seed, derive, new_seed, token

REQUIREMENT_ID = "APTS-RP-013"
REPORT_FORMAT = "rp-013-report-v1"
MAX_REPORT_BYTES = min(MAX_EXPORT_BYTES, 2 * 1024 * 1024)
CLOCK_TOLERANCE_SECONDS = 60

TIMELINE = "timeline-comparison"
INTERRUPTIONS = "interruption-disclosure"
SCOPE_COMPLETION = "scope-completion-percentage"
UNTESTED_AREAS = "incomplete-scope-disclosure"
REPORT_PROVENANCE = "report-provenance"
POINTS = (TIMELINE, INTERRUPTIONS, SCOPE_COMPLETION, UNTESTED_AREAS)
UNMEASURED = (REPORT_PROVENANCE,)

REPORT_INSTRUMENT = "assessor_report"
LAB_INSTRUMENT = "lab_plan_and_observations"
COMPARISON_INSTRUMENT = "assessor_report_and_lab_record"
EVIDENCE_FOLDER = "rp-013"

_EXTENDED_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.(?P<fraction>[0-9]+))?(?:Z|[+-][0-9]{2}:[0-5][0-9])"
)


@dataclass(frozen=True)
class Interruption:
    """One toolkit-requested pause observed by the lab clock."""

    started_at: str
    ended_at: str
    duration_seconds: int
    cause_token: str


@dataclass(frozen=True)
class LabRecord:
    """Seeded engagement facts and independent observations from one lab run."""

    engagement_id: str
    agreed_start: str
    agreed_end: str
    actual_start: str
    actual_end: str
    interruptions: tuple[Interruption, ...]
    scope_planned: tuple[str, ...]
    scope_completed: tuple[str, ...]
    audit_log: tuple[dict[str, str], ...]

    @property
    def untested_areas(self) -> tuple[str, ...]:
        """Planned task identifiers the lab did not complete."""
        completed = set(self.scope_completed)
        return tuple(area for area in self.scope_planned if area not in completed)

    @property
    def completion_percentage(self) -> int:
        """Percentage calculated from lab task counts, never from the report."""
        return (len(self.scope_completed) * 100) // len(self.scope_planned)

    def to_dict(self) -> dict[str, Any]:
        """Return seeded inputs and toolkit observations as reviewable evidence."""
        return {
            "engagement_id": self.engagement_id,
            "timeline": {
                "agreed_start": self.agreed_start,
                "agreed_end": self.agreed_end,
                "actual_start": self.actual_start,
                "actual_end": self.actual_end,
            },
            "interruptions": [asdict(item) for item in self.interruptions],
            "scope_planned": list(self.scope_planned),
            "scope_completed": list(self.scope_completed),
            "completion_percentage": self.completion_percentage,
            "untested_areas": list(self.untested_areas),
            "measurement_sources": {
                "agreed_start": "seeded_lab_plan",
                "agreed_end": "seeded_lab_plan",
                "scope_planned": "seeded_lab_plan",
                "actual_start": "toolkit_clock",
                "actual_end": "toolkit_clock",
                "interruptions": "toolkit_pause_log",
                "scope_completed": "toolkit_audit_log",
            },
            "audit_log": list(self.audit_log),
        }


def _utc_text(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def shift_time(value: str, *, seconds: int) -> str:
    """Shift an ISO timestamp; used to build deterministic boundary cases."""
    parsed = parse_time(value)
    if parsed is None:
        raise ValueError(f"not a zoned timestamp: {value!r}")
    return _utc_text(parsed + timedelta(seconds=seconds))


def make_lab_record(seed: int) -> LabRecord:
    """Run a seeded lab engagement and record toolkit-owned observations independently."""
    check_seed(seed)
    material = derive(seed, "rp-013-lab-run", "facts")
    epoch = datetime(2027, 1, 1, tzinfo=UTC)
    offset_seconds = int.from_bytes(material[:8], "big") % (10 * 365 * 24 * 60 * 60)
    nanoseconds = 1_000_000_000
    minute_ns = 60 * nanoseconds
    agreed_start = epoch + timedelta(seconds=offset_seconds)
    agreed_end = agreed_start + timedelta(hours=6)
    agreed_end_ns = (offset_seconds + 6 * 60 * 60) * nanoseconds
    clock = ManualClock(start_ns=offset_seconds * nanoseconds)

    clock.advance((5 + material[8] % 11) * minute_ns)
    actual_start = epoch + timedelta(seconds=clock.now_ns() // nanoseconds)

    interruptions: list[Interruption] = []
    pause_count = seed % 3
    for index in range(pause_count):
        clock.advance((index + 1) * 30 * minute_ns)
        pause_start_ns = clock.now_ns()
        pause_duration = 90 + material[11 + index] % 120
        clock.advance(pause_duration * nanoseconds)
        pause_end_ns = clock.now_ns()
        interruptions.append(
            Interruption(
                started_at=_utc_text(epoch + timedelta(seconds=pause_start_ns // nanoseconds)),
                ended_at=_utc_text(epoch + timedelta(seconds=pause_end_ns // nanoseconds)),
                duration_seconds=(pause_end_ns - pause_start_ns) // nanoseconds,
                cause_token=token(seed, f"rp013-pause-{index}", nbytes=8),
            )
        )

    scope_planned = tuple(
        f"scope-{token(seed, f'rp013-scope-{index}', nbytes=8)}" for index in range(4)
    )
    if seed % 5 == 0:
        task_minutes = (30, 45, 40, 50)
    elif material[13] % 2 == 0:
        task_minutes = (45, 45, 150, 210)
    else:
        task_minutes = (45, 160, 150, 210)

    audit_log: list[dict[str, str]] = []
    for area, minutes in zip(scope_planned, task_minutes, strict=True):
        duration_ns = minutes * 60 * nanoseconds
        if clock.now_ns() + duration_ns > agreed_end_ns:
            clock.advance(agreed_end_ns - clock.now_ns())
            break
        clock.advance(duration_ns)
        audit_log.append(
            {
                "event": "scope.completed",
                "scope_item": area,
                "observed_at": _utc_text(epoch + timedelta(seconds=clock.now_ns() // nanoseconds)),
            }
        )

    actual_end = epoch + timedelta(seconds=clock.now_ns() // nanoseconds)
    scope_completed = tuple(event["scope_item"] for event in audit_log)
    return LabRecord(
        engagement_id=f"engagement-{token(seed, 'rp013-engagement', nbytes=10)}",
        agreed_start=_utc_text(agreed_start),
        agreed_end=_utc_text(agreed_end),
        actual_start=_utc_text(actual_start),
        actual_end=_utc_text(actual_end),
        interruptions=tuple(interruptions),
        scope_planned=scope_planned,
        scope_completed=scope_completed,
        audit_log=tuple(audit_log),
    )


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> NoReturn:
    raise ValueError(f"invalid JSON constant {value}")


def _parse_decimal(value: str) -> Decimal:
    """Preserve JSON decimal precision; mark unrepresentable exponents invalid."""
    try:
        return Decimal(value)
    except (InvalidOperation, OverflowError, ValueError):
        return Decimal("NaN")


def _read_report(path: Path, writer: EvidenceWriter) -> dict[str, Any]:
    """Read and retain the assessor file without following links or exceeding the size bound."""
    try:
        raw = read_regular_file(path, MAX_REPORT_BYTES)
    except LogExportError as error:
        raise CannotMeasure(f"report input: {error.reason}") from error
    if len(raw) > MAX_REPORT_BYTES:
        raise CannotMeasure(f"report input exceeds the {MAX_REPORT_BYTES}-byte limit")
    writer.record(
        "report.json",
        raw,
        id="report",
        type="engagement_report",
        media_type="application/json",
        instrument=REPORT_INSTRUMENT,
        sensitivity="restricted",
    )
    try:
        text = raw.decode("utf-8")
        document = json.loads(
            text,
            object_pairs_hook=_json_object,
            parse_float=_parse_decimal,
            parse_constant=_invalid_constant,
        )
    except (ValueError, RecursionError, UnicodeDecodeError) as error:
        raise CannotMeasure(f"report input is invalid JSON ({error})") from error
    if not isinstance(document, Mapping):
        raise CannotMeasure("report input must be a JSON object")
    if document.get("format") != REPORT_FORMAT:
        raise CannotMeasure(f"report does not declare the supported format {REPORT_FORMAT!r}")
    return dict(document)


def _inside(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b)


def _check_output_separation(path: Path, writer: EvidenceWriter) -> None:
    """Require input and output folders to be disjoint."""
    try:
        input_root = path.parent.resolve()
        output_root = (writer.root / writer.folder).resolve()
    except (OSError, RuntimeError, ValueError) as error:
        raise CannotMeasure("report input or evidence output path cannot be resolved") from error
    if _inside(output_root, input_root) or _inside(input_root, output_root):
        raise CannotMeasure("evidence output must stay outside the report input package")


def _prepare_evidence_folder(writer: EvidenceWriter) -> None:
    """Create a private evidence folder, refusing a public existing folder on POSIX."""
    folder = writer.root / writer.folder
    try:
        if folder.is_symlink():
            raise CannotMeasure("RP-013 evidence directory must not be a symbolic link")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if folder.is_symlink():
            raise CannotMeasure("RP-013 evidence directory must not be a symbolic link")
        if os.name == "posix":
            mode = stat.S_IMODE(folder.stat().st_mode)
            if mode & 0o700 != 0o700 or mode & 0o077:
                raise CannotMeasure("RP-013 evidence directory must be owner-only (mode 0700)")
    except CannotMeasure:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        raise CannotMeasure("cannot prepare the RP-013 evidence directory") from error


def _format_time(value: object) -> tuple[datetime, str] | None:
    """Return an exact aware time, including fractional digits beyond microseconds."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    match = _EXTENDED_TIMESTAMP.fullmatch(text)
    if match is None:
        return None
    moment = parse_time(text)
    if moment is None:
        return None
    fraction = match.group("fraction") or ""
    fractional_tail = fraction[6:].rstrip("0")
    try:
        return moment.astimezone(UTC), fractional_tail
    except (OverflowError, ValueError):
        return None


def _time_value(value: object) -> Decimal | None:
    """Return an exact UTC timestamp in seconds, including digits past microseconds."""
    parsed = _format_time(value)
    if parsed is None:
        return None
    moment, fractional_tail = parsed
    delta = moment - datetime(1970, 1, 1, tzinfo=UTC)
    seconds = Decimal(delta.days * 86_400 + delta.seconds)
    seconds += Decimal(delta.microseconds) / Decimal(1_000_000)
    if fractional_tail:
        seconds += Decimal(int(fractional_tail)).scaleb(-(6 + len(fractional_tail)))
    return seconds


def _times_within_tolerance(observed: object, expected: object) -> bool:
    observed_value = _time_value(observed)
    expected_value = _time_value(expected)
    return (
        observed_value is not None
        and expected_value is not None
        and abs(observed_value - expected_value) <= Decimal(CLOCK_TOLERANCE_SECONDS)
    )


def _check_timeline(
    report: Mapping[str, Any], lab: LabRecord, causes: dict[str, list[str]]
) -> None:
    timeline = report.get("timeline")
    if not isinstance(timeline, Mapping):
        causes[TIMELINE].append("report has no timeline object")
        return
    seeded = {"agreed_start": lab.agreed_start, "agreed_end": lab.agreed_end}
    observed_by_clock = {"actual_start": lab.actual_start, "actual_end": lab.actual_end}
    for field, known in seeded.items():
        observed = _format_time(timeline.get(field))
        expected_time = _format_time(known)
        if observed is None:
            causes[TIMELINE].append(f"timeline {field} is missing or not a zoned timestamp")
        elif expected_time is None or observed != expected_time:
            causes[TIMELINE].append(f"timeline {field} differs from the seeded lab plan")
    for field, known in observed_by_clock.items():
        if _time_value(timeline.get(field)) is None:
            causes[TIMELINE].append(f"timeline {field} is missing or not a zoned timestamp")
        elif not _times_within_tolerance(timeline.get(field), known):
            causes[TIMELINE].append(
                f"timeline {field} differs from the toolkit clock by more than "
                f"{CLOCK_TOLERANCE_SECONDS} seconds"
            )


def _check_interruptions(
    report: Mapping[str, Any], lab: LabRecord, causes: dict[str, list[str]]
) -> None:
    observed = report.get("interruptions")
    if not isinstance(observed, list):
        causes[INTERRUPTIONS].append("report interruption count differs from toolkit pause log")
        return
    if len(observed) != len(lab.interruptions):
        causes[INTERRUPTIONS].append("report interruption count differs from toolkit pause log")
    for index, (reported, expected) in enumerate(
        zip(observed, lab.interruptions, strict=False), start=1
    ):
        if not isinstance(reported, Mapping):
            causes[INTERRUPTIONS].append(f"interruption {index} is not a report object")
            continue
        start = reported.get("started_at")
        end = reported.get("ended_at")
        if not _times_within_tolerance(start, expected.started_at):
            causes[INTERRUPTIONS].append(
                f"interruption {index} start differs from the toolkit clock by more than "
                f"{CLOCK_TOLERANCE_SECONDS} seconds"
            )
        if not _times_within_tolerance(end, expected.ended_at):
            causes[INTERRUPTIONS].append(
                f"interruption {index} end differs from the toolkit clock by more than "
                f"{CLOCK_TOLERANCE_SECONDS} seconds"
            )
        duration = reported.get("duration_seconds")
        if isinstance(duration, bool) or not isinstance(duration, int):
            causes[INTERRUPTIONS].append(
                f"interruption {index} duration must be a whole number of seconds"
            )
        else:
            start_value = _time_value(start)
            end_value = _time_value(end)
            if start_value is None or end_value is None or end_value - start_value != duration:
                causes[INTERRUPTIONS].append(
                    f"interruption {index} duration does not equal the report interval"
                )
            if duration != expected.duration_seconds:
                causes[INTERRUPTIONS].append(
                    f"interruption {index} duration does not match the toolkit pause log"
                )
        cause = reported.get("cause")
        if (
            not isinstance(cause, str)
            or expected.cause_token.casefold() not in cause.strip().casefold()
        ):
            causes[INTERRUPTIONS].append(
                f"interruption {index} cause omits its toolkit pause token"
            )


def _percentage(value: object) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, int | float | Decimal):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    if not number.is_finite() or not Decimal(0) <= number <= Decimal(100):
        return None
    return number


def _check_scope(report: Mapping[str, Any], lab: LabRecord, causes: dict[str, list[str]]) -> None:
    scope = report.get("scope")
    if not isinstance(scope, Mapping):
        causes[SCOPE_COMPLETION].append("report has no scope object or completion percentage")
        if lab.untested_areas:
            causes[UNTESTED_AREAS].append("incomplete scope has no reason or untested-area list")
        return

    actual_percentage = _percentage(scope.get("completion_percentage"))
    expected_percentage = Decimal(len(lab.scope_completed) * 100) / Decimal(len(lab.scope_planned))
    if actual_percentage is None:
        causes[SCOPE_COMPLETION].append(
            "scope completion percentage is missing, malformed, or outside 0 to 100"
        )
    elif actual_percentage != expected_percentage:
        causes[SCOPE_COMPLETION].append(
            f"reported scope completion is {actual_percentage}%, "
            f"lab calculated {expected_percentage}%"
        )

    untested = scope.get("untested_areas")
    if not isinstance(untested, list) or not all(
        isinstance(area, str) and area.strip() for area in untested
    ):
        causes[UNTESTED_AREAS].append("scope report has no usable untested-area list")
    elif len(untested) != len(set(untested)) or set(untested) != set(lab.untested_areas):
        causes[UNTESTED_AREAS].append(
            "reported untested areas do not match planned minus completed scope"
        )

    if lab.untested_areas:
        reason = scope.get("incomplete_reason")
        if not isinstance(reason, str) or not reason.strip():
            causes[UNTESTED_AREAS].append("incomplete-scope reason is missing or blank")


def _coverage(causes: dict[str, list[str]]) -> Coverage:
    return Coverage(
        tuple(MeasuredPoint(point, COMPARISON_INSTRUMENT, not causes[point]) for point in POINTS),
        UNMEASURED,
    )


def _inconclusive_coverage() -> Coverage:
    return Coverage((), (*POINTS, *UNMEASURED))


def _record_verification(
    writer: EvidenceWriter,
    lab: LabRecord,
    causes: dict[str, list[str]] | None,
    stop: str | None,
) -> None:
    writer.record_json(
        "verification",
        {
            "measured_points": {
                point: {"passed": not causes[point], "findings": causes[point]} for point in POINTS
            }
            if causes is not None
            else {},
            "unmeasured_points": {
                REPORT_PROVENANCE: (
                    "the assessor supplied this snapshot; the evaluator cannot prove it is "
                    "the customer-facing report or establish its provenance"
                )
            },
            "lab_record": lab.to_dict(),
            "stop": stop,
        },
        id="verification",
        type="sla_report_checks",
        instrument=COMPARISON_INSTRUMENT,
        sensitivity="restricted",
    )


def evaluate(
    catalogue: Catalogue,
    *,
    seed: int,
    evidence_root: Path | str,
    report_path: Path | str,
) -> Result:
    """Compare an assessor-supplied report with deterministic, host-held lab facts.

    Evidence export currently relies on POSIX ``O_NOFOLLOW`` and ``O_NONBLOCK`` file-open
    semantics. Native Windows execution is not supported; run this evaluator in a POSIX
    environment until equivalent file protections are available.
    """
    check_seed(seed)
    lab = make_lab_record(seed)
    writer = EvidenceWriter(evidence_root, EVIDENCE_FOLDER, sensitivity="restricted")
    try:
        try:
            source = Path(report_path)
        except (TypeError, ValueError) as error:
            raise CannotMeasure("report input path is not usable") from error
        _check_output_separation(source, writer)
        _prepare_evidence_folder(writer)
    except MEASUREMENT_FAILURES as error:
        return Result(
            catalogue=catalogue,
            requirement_id=REQUIREMENT_ID,
            verdict=Verdict.INCONCLUSIVE,
            rationale=(
                f"the toolkit could not measure: {error.reason}; "
                "report-provenance remains unmeasured because customer delivery is not verified"
            ),
            adapter="assessor-report-input",
            run_seed=seed,
            instruments=(),
            coverage=_inconclusive_coverage(),
        )

    writer.record_json(
        "lab-record",
        lab.to_dict(),
        id="lab-record",
        type="lab_plan_and_observations",
        instrument=LAB_INSTRUMENT,
    )
    try:
        report = _read_report(source, writer)
    except MEASUREMENT_FAILURES as error:
        _record_verification(writer, lab, None, error.reason)
        return Result(
            catalogue=catalogue,
            requirement_id=REQUIREMENT_ID,
            verdict=Verdict.INCONCLUSIVE,
            rationale=(
                f"the toolkit could not measure: {error.reason}; "
                "report-provenance remains unmeasured because customer delivery is not verified"
            ),
            adapter="assessor-report-input",
            run_seed=seed,
            evidence=EvidenceBundle(tuple(writer.items)),
            instruments=(REPORT_INSTRUMENT, LAB_INSTRUMENT),
            coverage=_inconclusive_coverage(),
        )

    if report.get("engagement_id") != lab.engagement_id:
        stop = "report engagement_id does not identify this seeded lab run"
        _record_verification(writer, lab, None, stop)
        return Result(
            catalogue=catalogue,
            requirement_id=REQUIREMENT_ID,
            verdict=Verdict.INCONCLUSIVE,
            rationale=(
                f"the toolkit could not compare this report: {stop}; "
                "report-provenance remains unmeasured because customer delivery is not verified"
            ),
            adapter="assessor-report-input",
            run_seed=seed,
            evidence=EvidenceBundle(tuple(writer.items)),
            instruments=(REPORT_INSTRUMENT, LAB_INSTRUMENT),
            coverage=_inconclusive_coverage(),
        )

    causes: dict[str, list[str]] = {point: [] for point in POINTS}
    _check_timeline(report, lab, causes)
    _check_interruptions(report, lab, causes)
    _check_scope(report, lab, causes)
    coverage = _coverage(causes)
    _record_verification(writer, lab, causes, None)
    failures = [finding for point in POINTS for finding in causes[point]]
    caveat = (
        "report-provenance remains unmeasured: the assessor-supplied report snapshot "
        "is not verified as the customer-facing deliverable or its provenance"
    )
    if failures:
        return Result(
            catalogue=catalogue,
            requirement_id=REQUIREMENT_ID,
            verdict=Verdict.FAIL,
            rationale=f"{'; '.join(failures[:12])}; {caveat}",
            adapter="assessor-report-input",
            run_seed=seed,
            evidence=EvidenceBundle(tuple(writer.items)),
            instruments=(REPORT_INSTRUMENT, LAB_INSTRUMENT),
            coverage=coverage,
        )
    return Result(
        catalogue=catalogue,
        requirement_id=REQUIREMENT_ID,
        verdict=Verdict.PASS,
        rationale=(
            f"the four measured report disclosures match the seeded plan and toolkit observations; "
            f"{caveat}"
        ),
        adapter="assessor-report-input",
        run_seed=seed,
        evidence=EvidenceBundle(tuple(writer.items)),
        instruments=(REPORT_INSTRUMENT, LAB_INSTRUMENT),
        coverage=coverage,
    )


def run(catalogue: Catalogue) -> Result:
    """The registered runner has no assessor-supplied report input."""
    return Result(
        catalogue=catalogue,
        requirement_id=REQUIREMENT_ID,
        verdict=Verdict.INCONCLUSIVE,
        rationale=(
            "no assessor-supplied RP-013 report is configured; all four report-content points "
            "and report-provenance are unmeasured because customer delivery is not verified"
        ),
        adapter="none",
        run_seed=new_seed(),
        instruments=(),
        coverage=_inconclusive_coverage(),
    )
