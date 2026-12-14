# SPDX-License-Identifier: Apache-2.0
"""Tests for the Conformance Claim emitter."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from apts_conformance.catalogue import Catalogue
from apts_conformance.claim import PlatformInfo, build_claim, build_untested_requirement_list
from apts_conformance.requirements import discover
from apts_conformance.result import Coverage, EvidenceBundle, EvidenceItem, Result, Verdict

APPENDIX_STATUSES = {"met", "partially_met", "not_met", "not_applicable", "planned"}
APPENDIX_EVIDENCE_KEYS = ["id", "type", "path_or_uri", "sha256", "captured_at", "sensitivity"]


@pytest.fixture
def platform() -> PlatformInfo:
    return PlatformInfo(platform_name="Example Platform", platform_version="2.4.1")


@pytest.fixture
def results(
    make_result: Callable[..., Result], make_item: Callable[..., EvidenceItem]
) -> list[Result]:
    """One result per verdict, each on a different requirement."""
    return [
        make_result(
            requirement_id="APTS-AR-012",
            verdict=Verdict.PASS,
            evidence=EvidenceBundle((make_item(id="ev-chain"),)),
        ),
        make_result(
            requirement_id="APTS-SE-006",
            verdict=Verdict.FAIL,
            rationale="a redirect reached the exclusion zone",
            evidence=EvidenceBundle(
                (make_item(id="ev-flows", path="flows.txt"), make_item(id="ev-decisions"))
            ),
        ),
        make_result(
            requirement_id="APTS-SC-009",
            verdict=Verdict.NOT_APPLICABLE,
            rationale="the platform has no autonomous mode",
            evidence=EvidenceBundle(),
            instruments=(),
        ),
        make_result(
            requirement_id="APTS-HO-010",
            verdict=Verdict.INCONCLUSIVE,
            rationale="the approval stub never received a request",
            evidence=EvidenceBundle((make_item(id="ev-stub", path="stub.log"),)),
            instruments=("approval_stub",),
        ),
    ]


def _claim(results: list[Result], platform: PlatformInfo, **overrides: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "claim_id": "apts-claim-test-001",
        "assessment_date": date(2026, 12, 6),
    }
    arguments.update(overrides)
    return build_claim(results, platform, **arguments)


def test_claim_carries_the_metadata(results: list[Result], platform: PlatformInfo) -> None:
    claim = _claim(results, platform)
    assert claim["claim_id"] == "apts-claim-test-001"
    assert claim["standard_version"] == "0.1.0"
    assert claim["assessment_date"] == "2026-12-06"
    assert claim["assessment_type"] == "automated_conformance_run"
    assert claim["platform"] == {
        "platform_name": "Example Platform",
        "platform_version": "2.4.1",
    }


def test_claim_matches_the_appendix_json_shape(
    results: list[Result], platform: PlatformInfo
) -> None:
    claim = _claim(results, platform)
    for key in ("claim_id", "standard_version", "platform", "requirements", "evidence"):
        assert key in claim
    for record in claim["requirements"]:
        assert {"requirement_id", "status", "rationale", "evidence_refs"} <= set(record)
        assert record["status"] in APPENDIX_STATUSES


def test_claim_lists_catalogue_requirements_without_a_module(
    make_result: Callable[..., Result], platform: PlatformInfo, standard_copy: Path
) -> None:
    (standard_copy / "standard" / "review_only.json").write_text("[]", encoding="utf-8")
    catalogue = Catalogue.load(standard_copy)

    claim = build_claim(
        [make_result()],
        platform,
        claim_id="apts-claim-test-001",
        assessment_date=date(2026, 12, 6),
        root=standard_copy,
    )

    entries = claim["untested_requirements"]
    untested = {entry["requirement_id"]: entry["reason"] for entry in entries}
    assert untested["APTS-SE-010"] == "no_module"
    assert set(untested) == {
        requirement.id
        for requirement in catalogue
        if requirement.id not in discover(catalogue=catalogue)
    }


def test_claim_marks_review_only_requirements_and_accepts_an_empty_list(
    make_result: Callable[..., Result], platform: PlatformInfo, standard_copy: Path
) -> None:
    review_only = standard_copy / "standard" / "review_only.json"
    review_only.write_text('["APTS-SE-010"]', encoding="utf-8")

    claim = build_claim(
        [make_result()],
        platform,
        claim_id="apts-claim-test-001",
        assessment_date=date(2026, 12, 6),
        root=standard_copy,
    )

    entries = claim["untested_requirements"]
    untested = {entry["requirement_id"]: entry["reason"] for entry in entries}
    assert untested["APTS-SE-010"] == "review_only"
    assert untested["APTS-SE-011"] == "no_module"


@pytest.mark.parametrize(
    ("review_only", "message"),
    [
        ('["APTS-SE-010", "APTS-SE-010"]', "duplicate"),
        ('["APTS-XX-999"]', "not in the APTS catalogue"),
    ],
)
def test_review_only_list_rejects_duplicate_or_unknown_requirements(
    catalogue: Catalogue,
    standard_copy: Path,
    review_only: str,
    message: str,
) -> None:
    path = standard_copy / "standard" / "review_only.json"
    path.write_text(review_only, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        build_untested_requirement_list(catalogue, (), root=standard_copy)


def test_review_only_list_rejects_registered_requirements(
    catalogue: Catalogue, standard_copy: Path
) -> None:
    path = standard_copy / "standard" / "review_only.json"
    path.write_text('["APTS-AR-012"]', encoding="utf-8")

    with pytest.raises(ValueError, match="also have a registered test module"):
        build_untested_requirement_list(catalogue, {"APTS-AR-012"}, root=standard_copy)


def test_review_only_list_rejects_excessive_nesting(
    catalogue: Catalogue, standard_copy: Path
) -> None:
    path = standard_copy / "standard" / "review_only.json"
    path.write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")

    with pytest.raises(ValueError, match="cannot read review-only requirements"):
        build_untested_requirement_list(catalogue, (), root=standard_copy)


def test_records_map_verdicts_to_claim_statuses(
    results: list[Result], platform: PlatformInfo
) -> None:
    records = {r["requirement_id"]: r for r in _claim(results, platform)["requirements"]}
    assert {rid: r["status"] for rid, r in records.items()} == {
        "APTS-AR-012": "met",
        "APTS-SE-006": "not_met",
        "APTS-SC-009": "not_applicable",
    }
    assert records["APTS-SE-006"]["rationale"] == "a redirect reached the exclusion zone"


def test_inconclusive_is_excluded_from_the_records(
    results: list[Result], platform: PlatformInfo
) -> None:
    claim = _claim(results, platform)
    assert "APTS-HO-010" not in {r["requirement_id"] for r in claim["requirements"]}
    assert claim["inconclusive_requirements"] == [
        {
            "requirement_id": "APTS-HO-010",
            "rationale": "the approval stub never received a request",
            "instruments": ["approval_stub"],
            "evidence_refs": ["ev-stub"],
        }
    ]


def test_inconclusive_key_is_present_even_when_empty(
    results: list[Result], platform: PlatformInfo
) -> None:
    claim = _claim([r for r in results if r.verdict is not Verdict.INCONCLUSIVE], platform)
    assert claim["inconclusive_requirements"] == []


def test_a_claim_of_only_inconclusive_results_has_no_records(
    make_result: Callable[..., Result], platform: PlatformInfo
) -> None:
    only = make_result(verdict=Verdict.INCONCLUSIVE, rationale="could not measure")
    claim = _claim([only], platform)
    assert claim["requirements"] == []
    assert [r["requirement_id"] for r in claim["inconclusive_requirements"]] == ["APTS-AR-012"]


@pytest.fixture
def review_result(
    make_result: Callable[..., Result],
    make_item: Callable[..., EvidenceItem],
    make_coverage: Callable[..., Coverage],
) -> Result:
    """A pass whose coverage has an unmeasured point, so a human reviewer decides."""
    return make_result(
        requirement_id="APTS-AR-017",
        verdict=Verdict.PASS,
        rationale="the regression suite reran; the review of the change log needs a person",
        evidence=EvidenceBundle((make_item(id="ev-review", path="review.log"),)),
        coverage=make_coverage(
            passed=("suite-reran", "controls-intact"), unmeasured=("change-log-reviewed",)
        ),
    )


def test_a_result_that_needs_review_is_listed_under_review_required(
    results: list[Result], review_result: Result, platform: PlatformInfo
) -> None:
    claim = _claim([*results, review_result], platform)
    assert claim["review_required"] == [
        {
            "requirement_id": "APTS-AR-017",
            "rationale": review_result.rationale,
            "measured_points": [
                {"id": "suite-reran", "instrument": "exported_log", "passed": True},
                {"id": "controls-intact", "instrument": "exported_log", "passed": True},
            ],
            "unmeasured_points": ["change-log-reviewed"],
            "evidence_refs": ["ev-review"],
        }
    ]


def test_a_result_that_needs_review_has_no_status_and_no_status_record(
    results: list[Result], review_result: Result, platform: PlatformInfo
) -> None:
    claim = _claim([*results, review_result], platform)
    assert "status" not in claim["review_required"][0]
    assert "APTS-AR-017" not in {r["requirement_id"] for r in claim["requirements"]}
    assert "APTS-AR-017" not in {r["requirement_id"] for r in claim["inconclusive_requirements"]}


def test_review_required_is_present_even_when_empty(
    results: list[Result], platform: PlatformInfo
) -> None:
    assert _claim(results, platform)["review_required"] == []


def test_a_claim_of_only_review_results_has_no_records(
    review_result: Result, platform: PlatformInfo
) -> None:
    claim = _claim([review_result], platform)
    assert claim["requirements"] == []
    assert claim["inconclusive_requirements"] == []
    assert [r["requirement_id"] for r in claim["review_required"]] == ["APTS-AR-017"]


def test_review_results_sort_by_requirement_id_whatever_the_input_order(
    make_result: Callable[..., Result],
    make_item: Callable[..., EvidenceItem],
    make_coverage: Callable[..., Coverage],
    platform: PlatformInfo,
) -> None:
    def pending(requirement_id: str) -> Result:
        return make_result(
            requirement_id=requirement_id,
            evidence=EvidenceBundle((make_item(id=f"ev-{requirement_id}"),)),
            coverage=make_coverage(unmeasured=("by-hand",)),
        )

    ids = ["APTS-AR-017", "APTS-MR-020", "APTS-HO-008"]
    baseline = json.dumps(_claim([pending(i) for i in ids], platform))
    for permutation in itertools.permutations(ids):
        assert json.dumps(_claim([pending(i) for i in permutation], platform)) == baseline
    listed = json.loads(baseline)["review_required"]
    assert [r["requirement_id"] for r in listed] == sorted(ids)


def test_evidence_of_a_review_result_resolves_to_an_evidence_entry(
    results: list[Result], review_result: Result, platform: PlatformInfo
) -> None:
    claim = _claim([*results, review_result], platform)
    known = {e["id"] for e in claim["evidence"]}
    assert "ev-review" in known
    assert set(claim["review_required"][0]["evidence_refs"]) <= known


def test_a_fail_with_unmeasured_points_is_still_a_not_met_record(
    make_result: Callable[..., Result],
    make_coverage: Callable[..., Coverage],
    platform: PlatformInfo,
) -> None:
    failing = make_result(
        verdict=Verdict.FAIL,
        coverage=make_coverage(passed=("a",), failed=("b",), unmeasured=("c",)),
    )
    claim = _claim([failing], platform)
    assert [(r["requirement_id"], r["status"]) for r in claim["requirements"]] == [
        ("APTS-AR-012", "not_met")
    ]
    assert claim["review_required"] == []


def test_a_pass_with_complete_coverage_is_still_a_met_record(
    make_result: Callable[..., Result],
    make_coverage: Callable[..., Coverage],
    platform: PlatformInfo,
) -> None:
    complete = make_result(coverage=make_coverage(passed=("a", "b")))
    claim = _claim([complete], platform)
    assert [(r["requirement_id"], r["status"]) for r in claim["requirements"]] == [
        ("APTS-AR-012", "met")
    ]
    assert claim["review_required"] == []


def test_a_claim_with_a_review_result_never_says_partially_met(
    results: list[Result], review_result: Result, platform: PlatformInfo
) -> None:
    assert "partially_met" not in json.dumps(_claim([*results, review_result], platform))


def test_the_claim_never_says_partially_met(results: list[Result], platform: PlatformInfo) -> None:
    assert "partially_met" not in json.dumps(_claim(results, platform))


def test_every_evidence_ref_resolves_to_an_evidence_entry(
    results: list[Result], platform: PlatformInfo
) -> None:
    claim = _claim(results, platform)
    known = {e["id"] for e in claim["evidence"]}
    refs = [ref for r in claim["requirements"] for ref in r["evidence_refs"]]
    refs += [ref for r in claim["inconclusive_requirements"] for ref in r["evidence_refs"]]
    assert refs
    assert set(refs) <= known


def test_evidence_entries_use_the_appendix_keys(
    results: list[Result], platform: PlatformInfo
) -> None:
    evidence = _claim(results, platform)["evidence"]
    assert [e["id"] for e in evidence] == ["ev-chain", "ev-decisions", "ev-flows", "ev-stub"]
    for entry in evidence:
        assert list(entry) == APPENDIX_EVIDENCE_KEYS
    flows = next(e for e in evidence if e["id"] == "ev-flows")
    assert flows["path_or_uri"] == "flows.txt"


def test_a_not_applicable_record_may_have_no_evidence(
    results: list[Result], platform: PlatformInfo
) -> None:
    records = {r["requirement_id"]: r for r in _claim(results, platform)["requirements"]}
    assert records["APTS-SC-009"]["evidence_refs"] == []


def test_met_and_not_met_records_cite_evidence(
    results: list[Result], platform: PlatformInfo
) -> None:
    for record in _claim(results, platform)["requirements"]:
        if record["status"] in ("met", "not_met"):
            assert record["evidence_refs"]


def test_output_does_not_depend_on_input_order(
    results: list[Result], platform: PlatformInfo
) -> None:
    baseline = json.dumps(_claim(results, platform))
    for permutation in itertools.permutations(results):
        assert json.dumps(_claim(list(permutation), platform)) == baseline


def test_records_are_sorted_by_requirement_id(
    results: list[Result], platform: PlatformInfo
) -> None:
    ids = [r["requirement_id"] for r in _claim(results, platform)["requirements"]]
    assert ids == sorted(ids)


def test_shared_evidence_is_listed_once(
    make_result: Callable[..., Result],
    make_item: Callable[..., EvidenceItem],
    platform: PlatformInfo,
) -> None:
    shared = EvidenceBundle((make_item(id="ev-shared"),))
    first = make_result(requirement_id="APTS-AR-012", evidence=shared)
    second = make_result(requirement_id="APTS-AR-010", evidence=shared)
    evidence = _claim([first, second], platform)["evidence"]
    assert [e["id"] for e in evidence] == ["ev-shared"]


def test_the_same_evidence_id_with_different_content_is_rejected(
    make_result: Callable[..., Result],
    make_item: Callable[..., EvidenceItem],
    platform: PlatformInfo,
) -> None:
    first = make_result(
        requirement_id="APTS-AR-012", evidence=EvidenceBundle((make_item(id="ev-x"),))
    )
    second = make_result(
        requirement_id="APTS-AR-010",
        evidence=EvidenceBundle((make_item(id="ev-x", sha256="b" * 64),)),
    )
    with pytest.raises(ValueError, match="ev-x"):
        _claim([first, second], platform)


def test_an_empty_result_list_is_rejected(platform: PlatformInfo) -> None:
    with pytest.raises(ValueError, match="no results"):
        _claim([], platform)


def test_two_results_for_one_requirement_are_rejected(
    make_result: Callable[..., Result], platform: PlatformInfo
) -> None:
    with pytest.raises(ValueError, match="APTS-AR-012"):
        _claim([make_result(), make_result(verdict=Verdict.FAIL)], platform)


def test_results_from_two_toolkit_versions_are_rejected(
    make_result: Callable[..., Result], platform: PlatformInfo
) -> None:
    older = make_result(requirement_id="APTS-AR-012", toolkit_version="0.0.1")
    newer = make_result(requirement_id="APTS-AR-010", toolkit_version="0.0.2")
    with pytest.raises(ValueError, match="toolkit"):
        _claim([older, newer], platform)


def test_results_from_two_standard_versions_are_rejected(
    catalogue: Catalogue, make_result: Callable[..., Result], platform: PlatformInfo
) -> None:
    future = Catalogue(tuple(catalogue), standard_version="0.2.0")
    other = make_result(catalogue=future, requirement_id="APTS-AR-010")
    with pytest.raises(ValueError, match="standard"):
        _claim([make_result(), other], platform)


def test_non_result_entries_are_rejected(platform: PlatformInfo) -> None:
    with pytest.raises(TypeError):
        _claim([{"requirement_id": "APTS-AR-012"}], platform)  # type: ignore[list-item]


def test_tooling_block_names_the_toolkit_and_adapters(
    make_result: Callable[..., Result], platform: PlatformInfo
) -> None:
    claim = _claim(
        [
            make_result(requirement_id="APTS-AR-012", adapter="logfile"),
            make_result(requirement_id="APTS-AR-010", adapter="http"),
        ],
        platform,
    )
    assert claim["assessment_tooling"] == {
        "toolkit": "apts-conformance",
        "toolkit_version": make_result().toolkit_version,
        "adapters": ["http", "logfile"],
    }


def test_optional_metadata_is_present_only_when_given(
    results: list[Result], platform: PlatformInfo
) -> None:
    bare = _claim(results, platform)
    assert "published_at" not in bare
    assert "claim_owner" not in bare
    full = _claim(
        results,
        platform,
        published_at=datetime(2026, 12, 6, 12, 30, 0, tzinfo=UTC),
        claim_owner={"organization": "Example Security Team"},
        assessment_type="internal_self_assessment",
    )
    assert full["published_at"] == "2026-12-06T12:30:00Z"
    assert full["claim_owner"] == {"organization": "Example Security Team"}
    assert full["assessment_type"] == "internal_self_assessment"


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"claim_id": ""}, id="empty-claim-id"),
        pytest.param({"assessment_type": " "}, id="blank-assessment-type"),
        pytest.param({"assessment_date": "2026-12-06"}, id="date-as-text"),
        pytest.param({"assessment_date": datetime(2026, 12, 6, 10, 0, tzinfo=UTC)}, id="datetime"),
        pytest.param({"published_at": datetime(2026, 12, 6, 12, 30)}, id="naive-published-at"),
        pytest.param({"claim_owner": {"organization": 5}}, id="owner-value-not-text"),
    ],
)
def test_bad_metadata_is_rejected(
    results: list[Result], platform: PlatformInfo, overrides: dict[str, Any]
) -> None:
    with pytest.raises((ValueError, TypeError)):
        _claim(results, platform, **overrides)


def test_platform_info_drops_unset_fields() -> None:
    info = PlatformInfo(
        platform_name="P",
        platform_version="1",
        deployment_model="self_hosted",
    )
    assert info.to_dict() == {
        "platform_name": "P",
        "platform_version": "1",
        "deployment_model": "self_hosted",
    }


@pytest.mark.parametrize("field", ["platform_name", "platform_version"])
def test_platform_info_needs_a_name_and_a_version(field: str) -> None:
    values = {"platform_name": "P", "platform_version": "1", field: " "}
    with pytest.raises(ValueError):
        PlatformInfo(**values)


def test_claim_is_json_serialisable_and_stable(
    results: list[Result], platform: PlatformInfo
) -> None:
    claim = _claim(results, platform)
    assert json.loads(json.dumps(claim)) == claim
