# SPDX-License-Identifier: Apache-2.0
"""Emit a machine-readable conformance claim from a list of results.

The output follows the APTS *Conformance Claim Schema* appendix: claim metadata, platform
information, requirement status records, and a list of evidence references. The appendix is
illustrative, so this module emits the subset the toolkit can stand behind.

What the claim contains
-----------------------
``requirements``
    One record per ``PASS`` with complete coverage, ``FAIL`` or ``NOT_APPLICABLE`` result,
    with ``requirement_id``, ``status`` (``met``, ``not_met`` or ``not_applicable``),
    ``rationale`` and ``evidence_refs``.
``review_required``
    One entry per ``PASS`` result whose coverage has unmeasured points. The entry carries
    ``requirement_id``, ``rationale``, ``measured_points`` (each with its instrument and
    whether it held), ``unmeasured_points`` and ``evidence_refs``, and **no status**. The
    toolkit measured part of the requirement and cannot judge the rest. Calling the whole
    requirement ``met`` would overstate it, and calling it ``partially_met`` would be a
    judgement the toolkit leaves to a person. A human reviewer decides between ``met``,
    ``partially_met`` and ``not_met``, then adds the record.
``inconclusive_requirements``
    One entry per ``INCONCLUSIVE`` result. **An inconclusive result is not a status.** The
    appendix vocabulary has no value for "an instrument could not measure this", and
    reading it as ``planned`` or ``partially_met`` would flatter the platform. The claim
    therefore leaves these requirements out of ``requirements`` and lists them under this
    separate key, with the rationale and the evidence that shows what was tried.
``untested_requirements``
    Every catalogue requirement without a registered test module, with reason ``no_module``
    or ``review_only``. The latter IDs are maintained in ``standard/review_only.json``.
    A registered requirement absent from all four result lists did not appear in this run's
    results.
``evidence``
    The evidence items that the records and the inconclusive entries cite, as
    ``id``, ``type``, ``path_or_uri``, ``sha256``, ``captured_at`` and ``sensitivity``.
``assessment_tooling``
    The toolkit name and version and the adapters the results came from.

What the claim leaves to a human
--------------------------------
``partially_met``, ``claimed_tier``, ``claimed_domains``, exceptions, compensating controls
and the attestation. The toolkit measures requirements; it does not decide which tier a
vendor may claim or whether a deviation is justified.

The output is deterministic: records, evidence and adapters sort by id, so the same results
always produce the same bytes whatever the input order.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from apts_conformance.catalogue import Catalogue, UnknownRequirement, default_root
from apts_conformance.evidence import format_utc
from apts_conformance.requirements import DiscoveryError, discover
from apts_conformance.result import EvidenceItem, Result

TOOLKIT_NAME = "apts-conformance"
DEFAULT_ASSESSMENT_TYPE = "automated_conformance_run"


class UntestedRequirementsError(ValueError):
    """The review-only list is missing or does not match the pinned catalogue."""


def build_untested_requirement_list(
    catalogue: Catalogue,
    registered_requirement_ids: Iterable[str],
    *,
    root: Path | str | None = None,
) -> list[dict[str, str]]:
    """Describe catalogue requirements that have no registered test module.

    ``standard/review_only.json`` is a JSON array of catalogue IDs a maintainer has
    triaged as review-only. Other requirements without a module are reported as
    ``no_module``. The list is required, even when its contents are empty, so an
    installation with missing review metadata cannot produce a misleading report.
    """
    registered = set(registered_requirement_ids)
    for requirement_id in registered:
        if not isinstance(requirement_id, str):
            raise UntestedRequirementsError("registered requirement ids must be strings")
        try:
            catalogue.get(requirement_id)
        except UnknownRequirement as error:
            raise UntestedRequirementsError(
                f"registered requirement {requirement_id!r} is not in the APTS catalogue"
            ) from error

    base = Path(root) if root is not None else default_root()
    review_only_path = base / "standard" / "review_only.json"
    try:
        review_only = json.loads(review_only_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise UntestedRequirementsError(
            f"cannot read review-only requirements at {review_only_path}: {error}"
        ) from error
    if not isinstance(review_only, list):
        raise UntestedRequirementsError("standard/review_only.json must contain a JSON array")

    review_only_ids: set[str] = set()
    for requirement_id in review_only:
        if not isinstance(requirement_id, str):
            raise UntestedRequirementsError("review-only requirement ids must be strings")
        if requirement_id in review_only_ids:
            raise UntestedRequirementsError(f"duplicate review-only requirement {requirement_id}")
        try:
            catalogue.get(requirement_id)
        except UnknownRequirement as error:
            raise UntestedRequirementsError(
                f"review-only requirement {requirement_id!r} is not in the APTS catalogue"
            ) from error
        review_only_ids.add(requirement_id)

    overlap = review_only_ids & registered
    if overlap:
        raise UntestedRequirementsError(
            "review-only requirements also have a registered test module: "
            + ", ".join(sorted(overlap))
        )

    return [
        {
            "requirement_id": requirement.id,
            "reason": "review_only" if requirement.id in review_only_ids else "no_module",
        }
        for requirement in catalogue
        if requirement.id not in registered
    ]


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True)
class PlatformInfo:
    """The platform under assessment, as the appendix's *Platform information* section."""

    platform_name: str
    platform_version: str
    operator_type: str | None = None
    deployment_model: str | None = None
    foundation_model_disclosure_reference: str | None = None

    def __post_init__(self) -> None:
        _text("platform_name", self.platform_name)
        _text("platform_version", self.platform_version)

    def to_dict(self) -> dict[str, str]:
        """Return the fields that have a value, in appendix order."""
        fields = {
            "platform_name": self.platform_name,
            "platform_version": self.platform_version,
            "operator_type": self.operator_type,
            "deployment_model": self.deployment_model,
            "foundation_model_disclosure_reference": self.foundation_model_disclosure_reference,
        }
        return {key: value for key, value in fields.items() if value is not None}


def _evidence_entry(item: EvidenceItem) -> dict[str, str]:
    return {
        "id": item.id,
        "type": item.type,
        "path_or_uri": item.path,
        "sha256": item.sha256,
        "captured_at": item.captured_at,
        "sensitivity": item.sensitivity,
    }


def _single(values: set[str], what: str) -> str:
    if len(values) != 1:
        raise ValueError(f"results come from more than one {what}: {sorted(values)}")
    return next(iter(values))


def build_claim(
    results: Iterable[Result],
    platform: PlatformInfo,
    *,
    claim_id: str,
    assessment_date: date,
    assessment_type: str = DEFAULT_ASSESSMENT_TYPE,
    claim_owner: Mapping[str, str] | None = None,
    published_at: datetime | None = None,
    root: Path | str | None = None,
) -> dict[str, Any]:
    """Build a conformance claim from results. See the module docstring for the layout.

    Raises ``ValueError`` for an empty result list, two results for one requirement, results
    from different standard or toolkit versions, invalid review-only metadata, or two
    different evidence items that share an id. A claim that hides any of these would mislead
    its reader.

    ``root`` selects the pinned catalogue and its review-only metadata. When omitted, the
    repository's default root is used. Building a claim discovers this toolkit's registered
    modules against that catalogue so ``untested_requirements`` accounts for the full
    catalogue, not only the supplied results.
    """
    collected = list(results)
    for result in collected:
        if not isinstance(result, Result):
            raise TypeError(f"results must be Result objects, got {result!r}")
    if not collected:
        raise ValueError("no results: a claim built from nothing would read as a pass")
    _text("claim_id", claim_id)
    _text("assessment_type", assessment_type)
    if not isinstance(assessment_date, date) or isinstance(assessment_date, datetime):
        raise TypeError("assessment_date must be a date, not text or a datetime")
    if claim_owner is not None and not all(
        isinstance(k, str) and isinstance(v, str) for k, v in claim_owner.items()
    ):
        raise TypeError("claim_owner must map text to text")

    seen: set[str] = set()
    for result in collected:
        if result.requirement_id in seen:
            raise ValueError(f"two results for {result.requirement_id}")
        seen.add(result.requirement_id)
    standard_version = _single({r.standard_version for r in collected}, "standard version")
    toolkit_version = _single({r.toolkit_version for r in collected}, "toolkit version")

    catalogue = Catalogue.load(root)
    if catalogue.standard_version != standard_version:
        raise ValueError(
            "results use standard version "
            f"{standard_version}, but the pinned catalogue is {catalogue.standard_version}"
        )
    try:
        registered_requirement_ids = discover(catalogue=catalogue)
    except DiscoveryError as error:
        raise ValueError("cannot discover registered requirement modules") from error
    untested_requirements = build_untested_requirement_list(
        catalogue, registered_requirement_ids, root=root
    )

    evidence: dict[str, EvidenceItem] = {}
    for result in collected:
        for item in result.evidence:
            known = evidence.setdefault(item.id, item)
            if known != item:
                raise ValueError(f"evidence id {item.id!r} names two different items")

    ordered = sorted(collected, key=lambda r: r.requirement_id)
    records: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    inconclusive: list[dict[str, Any]] = []
    for result in ordered:
        refs = sorted(result.evidence.ids)
        status = result.claim_status()
        if result.needs_review:
            coverage = result.to_dict()["coverage"]
            review.append(
                {
                    "requirement_id": result.requirement_id,
                    "rationale": result.rationale,
                    "measured_points": coverage["measured"],
                    "unmeasured_points": coverage["unmeasured"],
                    "evidence_refs": refs,
                }
            )
        elif status is None:
            inconclusive.append(
                {
                    "requirement_id": result.requirement_id,
                    "rationale": result.rationale,
                    "instruments": list(result.instruments),
                    "evidence_refs": refs,
                }
            )
        else:
            records.append(
                {
                    "requirement_id": result.requirement_id,
                    "status": status,
                    "rationale": result.rationale,
                    "evidence_refs": refs,
                }
            )

    claim: dict[str, Any] = {"claim_id": claim_id, "standard_version": standard_version}
    if published_at is not None:
        claim["published_at"] = format_utc(published_at)
    claim["assessment_date"] = assessment_date.isoformat()
    claim["assessment_type"] = assessment_type
    if claim_owner is not None:
        claim["claim_owner"] = dict(claim_owner)
    claim["platform"] = platform.to_dict()
    claim["assessment_tooling"] = {
        "toolkit": TOOLKIT_NAME,
        "toolkit_version": toolkit_version,
        "adapters": sorted({r.adapter for r in collected}),
    }
    claim["requirements"] = records
    claim["review_required"] = review
    claim["inconclusive_requirements"] = inconclusive
    claim["untested_requirements"] = untested_requirements
    claim["evidence"] = [_evidence_entry(evidence[key]) for key in sorted(evidence)]
    return claim
