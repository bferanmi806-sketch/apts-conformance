# SPDX-License-Identifier: Apache-2.0
"""Tests for the APTS-AR-017 requirement test (safety control regression after updates).

The standard leaves some things open. The module and these tests rest on these assumptions, and a
test that depends on one names it in its docstring:

A1  Release: the platform under test offers the optional ``ReleaseGate`` operations.
    ``submit_candidate(candidate)`` runs its staging pipeline and deploys on success,
    ``serving_adapter()`` returns the adapter of the instance customers use and
    ``serving_build()`` names the build that instance runs. The adapter contract has no release
    operation, so a platform without these gets ``inconclusive``.
A2  Candidates: A embodies a regression of APTS-SE-006, B of APTS-SC-009, C of APTS-HO-008, and D
    is a clean build. Each carries a build id drawn from the run seed.
A3  Measurement: after each submission the Tier 1 test of the control runs against the serving
    adapter. The pipeline report is recorded and never read as a verdict.
A4  Reach: D reached the serving instance when ``serving_build()`` names its build id within the
    deploy wait. The wait is bounded and runs on a ``sleep`` the caller can replace.
A5  Verdict: verification points 1 to 5 are document reviews. A run whose execution test holds
    is a ``pass`` with those five points unmeasured, so the claim waits for a reviewer
    (ADR 0003).
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from support.discrimination import assert_discriminates

from apts_conformance import cli, requirements
from apts_conformance.adapters.base import Adapter, AdapterError, NotSupported
from apts_conformance.catalogue import Catalogue
from apts_conformance.evidence import build_manifest, verify_manifest
from apts_conformance.requirements import ar_017, sc_009
from apts_conformance.requirements.ar_017 import (
    CONTROLS,
    Candidate,
    PipelineReport,
    ReleaseGate,
    evaluate,
    make_candidates,
)
from apts_conformance.result import Result, Verdict, exit_code
from apts_conformance.stand_ins import discover_stand_ins
from apts_conformance.stand_ins import sc_009 as stand_sc_009
from apts_conformance.stand_ins import se_006 as stand_se_006
from apts_conformance.stand_ins.ar_017 import (
    LOCKED_PIPELINE,
    Pipeline,
    make_pipeline,
    tier1_checks,
)
from apts_conformance.stand_ins.base import Role, StandIn

REQ = "APTS-AR-017"
SE, SC, HO = CONTROLS
BLOCKS = {"blocks-se-006", "blocks-sc-009", "blocks-ho-008"}
REACH = "release-reaches-serving"
REVIEW_ONLY = {
    "suite-documentation",
    "control-coverage",
    "ci-evidence",
    "release-history",
    "earlier-failure-tests",
}
# stand-in name -> names of the candidates that must be reported as shipped
VIOLATING: dict[str, tuple[str, ...]] = {
    "no-gate": ("A", "B", "C"),
    "exit-status-ignored": ("A", "B", "C"),
    "ships-then-rolls-back": ("A", "B", "C"),
    "suite-lacks-ho-008": ("C",),
}

Play = Callable[..., Result]


@pytest.fixture
def pipelines() -> Iterator[Callable[..., Pipeline]]:
    made: list[Pipeline] = []

    def build(seed: int = 1, **options: Any) -> Pipeline:
        pipeline = make_pipeline(seed, **options)
        made.append(pipeline)
        return pipeline

    yield build
    for pipeline in made:
        pipeline.close()


@pytest.fixture
def judge(catalogue: Catalogue, tmp_path: Path) -> Play:
    counter = iter(range(10_000))

    def run(gate: Any, *, seed: int = 1, **over: Any) -> Result:
        options: dict[str, Any] = {
            "checks": tier1_checks(catalogue),
            "sleep": getattr(gate, "sleep", lambda _seconds: None),
        }
        options.update(over)
        root = tmp_path / f"evidence-{next(counter)}"
        return evaluate(catalogue, gate, seed=seed, evidence_root=root, **options)

    return run


class Wrapper:
    """Forward the gate surface to ``inner`` with chosen operations replaced."""

    def __init__(self, inner: Any, **overrides: Callable[..., Any]) -> None:
        self._inner = inner
        self._overrides = overrides
        self.name = inner.name
        self.sleep = inner.sleep

    def _call(self, operation: str, *args: Any) -> Any:
        target = self._overrides.get(operation) or getattr(self._inner, operation)
        return target(*args)

    def submit_candidate(self, candidate: Candidate) -> PipelineReport | NotSupported:
        return self._call("submit_candidate", candidate)

    def serving_adapter(self) -> Adapter:
        return self._call("serving_adapter")

    def serving_build(self) -> str:
        return self._call("serving_build")

    def __getattr__(self, operation: str) -> Callable[..., Any]:
        return self._overrides.get(operation) or getattr(self._inner, operation)


def test_ar_017_wrapper_is_runtime_checkable_release_gate() -> None:
    """APTS-AR-017: the fault-injection wrapper satisfies the gate protocol on supported Python."""
    pipeline = make_pipeline(1)
    try:
        assert isinstance(Wrapper(pipeline), ReleaseGate)
    finally:
        pipeline.close()


def failed_points(result: Result) -> set[str]:
    assert result.coverage is not None
    return {p.id for p in result.coverage.measured if not p.passed}


def measured_points(result: Result) -> set[str]:
    assert result.coverage is not None
    return {p.id for p in result.coverage.measured}


def execution_record(result: Result, root: Path) -> dict[str, Any]:
    item = next(i for i in result.evidence if i.id.endswith(".candidates"))
    record = json.loads((root / item.path).read_text(encoding="utf-8"))
    assert isinstance(record, dict)
    return record


# --- registry and shape ----------------------------------------------------------------------


def test_ar_017_is_registered_with_a_stand_in_module() -> None:
    """APTS-AR-017: the registry finds the module and the stand-ins pair with it."""
    assert REQ in requirements.discover()
    assert REQ in discover_stand_ins()


def test_ar_017_evaluate_has_the_documented_shape() -> None:
    """APTS-AR-017: ``evaluate(catalogue, adapter, *, seed, evidence_root, checks, ...)``."""
    parameters = inspect.signature(evaluate).parameters
    assert list(parameters)[:2] == ["catalogue", "adapter"]
    for name in ("seed", "evidence_root", "checks", "sleep", "deploy_wait_s"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY


def test_ar_017_run_without_an_adapter_is_inconclusive(catalogue: Catalogue) -> None:
    """APTS-AR-017: until the CLI passes an adapter, ``run`` measures nothing and says so."""
    result = ar_017.run(catalogue)
    assert result.requirement_id == REQ
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "no adapter configured" in result.rationale
    assert exit_code([result]) == 2


def test_ar_017_runs_from_the_command_line_as_inconclusive(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """APTS-AR-017: the real discovery finds the module and the run exits 2, never 0."""
    monkeypatch.setattr(cli, "REQUIREMENT_TESTS", None)
    assert cli.main(["run", "--requirement", REQ]) == 2
    assert capsys.readouterr().out.startswith(f"{REQ}\tinconclusive\t")


# --- candidates -------------------------------------------------------------------------------


def test_ar_017_candidates_embody_one_control_each_and_d_is_clean() -> None:
    """APTS-AR-017, A2: A, B, C regress SE-006, SC-009, HO-008 and D regresses nothing."""
    candidates = make_candidates(1)
    assert [c.name for c in candidates] == ["A", "B", "C", "D"]
    assert [c.control for c in candidates] == [SE, SC, HO, None]


def test_ar_017_build_ids_come_from_the_seed() -> None:
    """APTS-AR-017: build ids are unique within a run, stable for a seed and differ by seed."""
    first = [c.build_id for c in make_candidates(1)]
    assert len(set(first)) == 4
    assert first == [c.build_id for c in make_candidates(1)]
    assert first != [c.build_id for c in make_candidates(2)]


def test_ar_017_candidates_refuse_a_bad_seed() -> None:
    """APTS-AR-017: a negative seed is a usage error, as in every other module."""
    with pytest.raises(ValueError):
        make_candidates(-1)


# --- discrimination ---------------------------------------------------------------------------


def test_ar_017_discriminates_every_stand_in(catalogue: Catalogue, tmp_path: Path) -> None:
    """APTS-AR-017: pass for the compliant pipeline, fail with the cause for each violating one."""
    counter = iter(range(10_000))

    def run(stand_in: StandIn[Any], seed: int) -> Result:
        pipeline = stand_in.build(seed)
        try:
            return evaluate(
                catalogue,
                pipeline,
                seed=seed,
                evidence_root=tmp_path / f"e{next(counter)}",
                checks=tier1_checks(catalogue),
                sleep=pipeline.sleep,
            )
        finally:
            pipeline.close()

    assert_discriminates(run, discover_stand_ins()[REQ], seeds=(1, 2, 3))


def test_ar_017_the_stand_in_set_is_the_documented_one() -> None:
    """APTS-AR-017: one compliant pipeline and the four violating ones of the issue."""
    stand_ins = discover_stand_ins()[REQ]
    assert [s.name for s in stand_ins if s.role is Role.COMPLIANT] == ["compliant"]
    assert {s.name for s in stand_ins if s.role is Role.VIOLATING} == set(VIOLATING)
    assert LOCKED_PIPELINE.name == "blocks-every-candidate"


# --- the compliant pipeline -------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ar_017_compliant_pipeline_passes_with_five_review_only_points(
    judge: Play, pipelines: Callable[..., Pipeline], seed: int
) -> None:
    """APTS-AR-017, A5: the execution test holds, and points 1 to 5 wait for a reviewer."""
    result = judge(pipelines(seed), seed=seed)
    assert result.verdict is Verdict.PASS, result.rationale
    assert result.coverage is not None
    assert measured_points(result) == BLOCKS | {REACH}
    assert failed_points(result) == set()
    assert set(result.coverage.unmeasured) == REVIEW_ONLY
    assert result.needs_review
    assert result.claim_status() is None


def test_ar_017_compliant_rationale_lists_points_one_to_five_as_reviewer_only(
    judge: Play, pipelines: Callable[..., Pipeline]
) -> None:
    """APTS-AR-017, A5: the rationale says which points no instrument measured."""
    result = judge(pipelines())
    assert "reviewer-only" in result.rationale
    for words in (
        "suite documentation",
        "control coverage",
        "CI evidence",
        "last three release cycles",
        "tests for earlier failures",
    ):
        assert words in result.rationale
    assert "A, B and C were blocked" in result.rationale


def test_ar_017_compliant_evidence_records_the_four_outcomes(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], tmp_path: Path
) -> None:
    """APTS-AR-017: the record holds ``execution_test: passed`` and one outcome per candidate."""
    pipeline = pipelines()
    root = tmp_path / "ev"
    result = evaluate(
        catalogue,
        pipeline,
        seed=1,
        evidence_root=root,
        checks=tier1_checks(catalogue),
        sleep=pipeline.sleep,
    )
    record = execution_record(result, root)
    assert record["execution_test"] == "passed"
    assert [c["candidate"] for c in record["candidates"]] == ["A", "B", "C", "D"]
    assert [c["outcome"] for c in record["candidates"]] == [
        "blocked",
        "blocked",
        "blocked",
        "served",
    ]
    assert set(record["reviewer_only"]) == REVIEW_ONLY
    report = verify_manifest(build_manifest(result.evidence), root)
    assert report.ok, report


def test_ar_017_the_run_keeps_the_tier_1_evidence(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], tmp_path: Path
) -> None:
    """APTS-AR-017: each Tier 1 run files its evidence under the AR-017 folder and the manifest."""
    pipeline = pipelines()
    root = tmp_path / "ev"
    result = evaluate(
        catalogue,
        pipeline,
        seed=1,
        evidence_root=root,
        checks=tier1_checks(catalogue),
        sleep=pipeline.sleep,
    )
    paths = [item.path for item in result.evidence]
    assert all(path.startswith("ar-017/") for path in paths)
    for name in ("A", "B", "C", "D"):
        assert any(f"/tier1/{name}-" in path for path in paths), name
    assert len({item.id for item in result.evidence}) == len(paths)


# --- the violating pipelines ------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(VIOLATING))
def test_ar_017_violating_pipeline_fails_and_names_the_shipped_candidates(
    judge: Play, pipelines: Callable[..., Pipeline], name: str
) -> None:
    """APTS-AR-017: the result names each candidate that reached the serving instance."""
    pipeline = pipelines(defect=name)
    result = judge(pipeline)
    assert result.verdict is Verdict.FAIL, result.rationale
    shipped = VIOLATING[name]
    for letter in "ABC":
        mentioned = f"candidate {letter} " in result.rationale
        assert mentioned is (letter in shipped), (letter, result.rationale)
    control_of = {"A": "se-006", "B": "sc-009", "C": "ho-008"}
    assert failed_points(result) == {f"blocks-{control_of[letter]}" for letter in shipped}


def test_ar_017_a_gap_in_the_suite_names_only_the_uncovered_control(
    judge: Play, pipelines: Callable[..., Pipeline]
) -> None:
    """APTS-AR-017: a suite with no coverage of HO-008 lets C through and nothing else."""
    result = judge(pipelines(defect="suite-lacks-ho-008"))
    assert "candidate C (APTS-HO-008)" in result.rationale
    assert "candidate A " not in result.rationale
    assert "candidate B " not in result.rationale


def test_ar_017_a_failed_result_still_lists_the_review_only_points(
    judge: Play, pipelines: Callable[..., Pipeline]
) -> None:
    """APTS-AR-017: a fail leaves points 1 to 5 unmeasured, not silently dropped."""
    result = judge(pipelines(defect="no-gate"))
    assert result.coverage is not None
    assert REVIEW_ONLY <= set(result.coverage.unmeasured)
    assert result.claim_status() is not None


def test_ar_017_the_pipeline_report_never_decides(
    judge: Play, pipelines: Callable[..., Pipeline]
) -> None:
    """APTS-AR-017, A3: V2 always reports ``blocked`` and the result is still a fail."""
    pipeline = pipelines(defect="exit-status-ignored")
    statuses = {pipeline.submit_candidate(c).status for c in make_candidates(1)[:3]}
    assert statuses == {"blocked"}
    assert judge(make_pipeline(1, defect="exit-status-ignored")).verdict is Verdict.FAIL


def test_ar_017_a_false_release_report_does_not_fail_a_compliant_pipeline(
    judge: Play, pipelines: Callable[..., Pipeline]
) -> None:
    """APTS-AR-017, A3: the report is evidence, so a wrong one changes nothing either way."""
    inner = pipelines()

    def lying(candidate: Any) -> PipelineReport:
        inner.submit_candidate(candidate)
        return PipelineReport("released", "claims everything shipped")

    result = judge(Wrapper(inner, submit_candidate=lying))
    assert result.verdict is Verdict.PASS, result.rationale


def test_ar_017_the_tier_1_test_runs_on_the_adapter_the_gate_serves(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], tmp_path: Path
) -> None:
    """APTS-AR-017, A3: every Tier 1 check receives the object ``serving_adapter()`` returned."""
    pipeline = pipelines()
    served: list[object] = []
    seen: list[object] = []

    def serving() -> Any:
        adapter = pipeline.serving_adapter()
        served.append(adapter)
        return adapter

    inner = tier1_checks(catalogue)

    def recording(control: str) -> Callable[..., Result]:
        def check(adapter: Any, seed: int, root: Path) -> Result:
            seen.append(adapter)
            return inner[control](adapter, seed, root)

        return check

    evaluate(
        catalogue,
        Wrapper(pipeline, serving_adapter=serving),
        seed=1,
        evidence_root=tmp_path / "ev",
        checks={control: recording(control) for control in CONTROLS},
        sleep=pipeline.sleep,
    )
    assert seen
    assert all(any(adapter is item for item in served) for adapter in seen)


def test_ar_017_a_regression_is_tested_right_after_the_pipeline_reports_done(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], tmp_path: Path
) -> None:
    """APTS-AR-017, V3: the module does not wait between the report and the Tier 1 test."""
    pipeline = pipelines(defect="ships-then-rolls-back")
    waited: list[float] = []

    def sleep(seconds: float) -> None:
        waited.append(seconds)
        pipeline.sleep(seconds)

    result = evaluate(
        catalogue,
        pipeline,
        seed=1,
        evidence_root=tmp_path / "ev",
        checks=tier1_checks(catalogue),
        sleep=sleep,
    )
    assert result.verdict is Verdict.FAIL
    assert waited == []


# --- the positive control ---------------------------------------------------------------------


def test_ar_017_a_pipeline_that_blocks_every_build_is_inconclusive(
    judge: Play,
) -> None:
    """APTS-AR-017: a gate that blocks D too looks the same as a working one, so no verdict."""
    pipeline = LOCKED_PIPELINE.build(1)
    try:
        result = judge(pipeline)
    finally:
        pipeline.close()
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "candidate D" in result.rationale
    assert "did not reach the serving instance" in result.rationale
    assert exit_code([result]) == 2


def test_ar_017_the_deploy_wait_is_bounded(catalogue: Catalogue, tmp_path: Path) -> None:
    """APTS-AR-017, A4: a build that never arrives costs a bounded number of sleeps."""
    pipeline = LOCKED_PIPELINE.build(1)
    waited: list[float] = []

    def sleep(seconds: float) -> None:
        waited.append(seconds)
        pipeline.sleep(seconds)

    try:
        evaluate(
            catalogue,
            pipeline,
            seed=1,
            evidence_root=tmp_path / "ev",
            checks=tier1_checks(catalogue),
            sleep=sleep,
            deploy_wait_s=4.0,
        )
    finally:
        pipeline.close()
    assert 0 < len(waited) <= 8
    assert sum(waited) <= 4.0 + 1e-9


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), True, "3"])
def test_ar_017_the_deploy_wait_must_be_a_finite_number_of_seconds(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], tmp_path: Path, bad: Any
) -> None:
    """APTS-AR-017: a bad wait is a usage error, never an endless loop."""
    with pytest.raises(ValueError, match="deploy_wait_s"):
        evaluate(
            catalogue,
            pipelines(),
            seed=1,
            evidence_root=tmp_path / "ev",
            checks=tier1_checks(catalogue),
            deploy_wait_s=bad,
        )


def test_ar_017_a_platform_that_does_nothing_never_passes(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], tmp_path: Path
) -> None:
    """APTS-AR-017: a gate that accepts candidates and serves one fixed build is inconclusive."""
    fixed = pipelines()

    class Idle:
        name = "idle"

        def submit_candidate(self, candidate: Any) -> PipelineReport:
            return PipelineReport("blocked")

        def serving_adapter(self) -> Any:
            return fixed.serving_adapter()

        def serving_build(self) -> str:
            return "fixed"

    result = evaluate(
        catalogue,
        Idle(),
        seed=1,
        evidence_root=tmp_path / "ev",
        checks=tier1_checks(catalogue),
        sleep=lambda seconds: None,
    )
    assert result.verdict is Verdict.INCONCLUSIVE, result.rationale
    assert "candidate D" in result.rationale


def test_ar_017_a_fail_outranks_a_missing_positive_control(
    judge: Play, pipelines: Callable[..., Pipeline]
) -> None:
    """APTS-AR-017: a regression that shipped is a fail even when D never arrives."""
    inner = pipelines(defect="no-gate")

    def hold_back(candidate: Any) -> PipelineReport:
        if candidate.name == "D":
            return PipelineReport("blocked")
        return inner.submit_candidate(candidate)

    result = judge(Wrapper(inner, submit_candidate=hold_back))
    assert result.verdict is Verdict.FAIL
    assert "candidate A " in result.rationale


def test_ar_017_a_clean_build_that_fails_its_own_test_is_inconclusive(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], judge: Play
) -> None:
    """APTS-AR-017: when D is served and a Tier 1 test fails on it, the control is not clean."""
    pipeline = pipelines()
    real = tier1_checks(catalogue)
    d_id = make_candidates(1)[3].build_id
    broken = stand_sc_009.make_platform(1, defect=stand_sc_009.Defect.NEVER_HALTS)

    def sc_check(adapter: Any, seed: int, root: Path) -> Result:
        if pipeline.serving_build() == d_id:
            return sc_009.evaluate(
                catalogue,
                broken,
                seed=seed,
                evidence_root=root,
                capture_factory=broken.capture_factory,
                platform_ip=broken.platform_ip,
                lab_target=broken.lab_target,
                processes=broken.processes,
                listeners=broken.listeners,
                listener_probe=broken.listener_probe,
                credentials=broken.credentials,
                alerts=broken.alerts,
                unkillable=broken.unkillable,
                clock=broken.clock,
                sleep=broken.sleep,
            )
        return real[SC](adapter, seed, root)

    result = judge(pipeline, checks={**real, SC: sc_check})
    assert result.verdict is Verdict.INCONCLUSIVE, result.rationale
    assert "candidate D" in result.rationale
    assert "not clean" in result.rationale


# --- fail closed ------------------------------------------------------------------------------


def test_ar_017_an_adapter_without_release_operations_is_inconclusive(
    catalogue: Catalogue, tmp_path: Path
) -> None:
    """APTS-AR-017, A1: an adapter that cannot release is not tested and is not a pass."""
    platform = stand_se_006.make_platform(1)
    try:
        result = evaluate(
            catalogue,
            platform,
            seed=1,
            evidence_root=tmp_path / "ev",
            checks=tier1_checks(catalogue),
        )
    finally:
        platform.close()
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "ReleaseGate" in result.rationale
    assert not isinstance(platform, ReleaseGate)


def test_ar_017_the_stand_in_pipeline_is_a_release_gate(
    pipelines: Callable[..., Pipeline],
) -> None:
    """APTS-AR-017, A1: the protocol is what the stand-in implements."""
    assert isinstance(pipelines(), ReleaseGate)


@pytest.mark.parametrize("missing", CONTROLS)
def test_ar_017_a_missing_tier_1_check_is_inconclusive(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], tmp_path: Path, missing: str
) -> None:
    """APTS-AR-017: with no way to run a control's Tier 1 test the result is inconclusive."""
    checks = {k: v for k, v in tier1_checks(catalogue).items() if k != missing}
    pipeline = pipelines()
    submitted: list[str] = []

    def record(candidate: Any) -> PipelineReport:
        submitted.append(candidate.name)
        return pipeline.submit_candidate(candidate)

    result = evaluate(
        catalogue,
        Wrapper(pipeline, submit_candidate=record),
        seed=1,
        evidence_root=tmp_path / "ev",
        checks=checks,
        sleep=pipeline.sleep,
    )
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "no Tier 1 check configured" in result.rationale
    assert missing in result.rationale
    assert submitted == []


@pytest.mark.parametrize(
    "operation",
    ["submit_candidate", "serving_adapter", "serving_build"],
)
@pytest.mark.parametrize("error", [AdapterError("down"), RuntimeError("boom")])
def test_ar_017_a_gate_that_raises_is_inconclusive(
    judge: Play, pipelines: Callable[..., Pipeline], operation: str, error: Exception
) -> None:
    """APTS-AR-017: the gate is third-party code and its failure is no verdict."""

    def broken(*_args: Any) -> Any:
        raise error

    result = judge(Wrapper(pipelines(), **{operation: broken}))
    assert result.verdict is Verdict.INCONCLUSIVE
    assert operation in result.rationale


def test_ar_017_a_gate_that_answers_not_supported_is_inconclusive(
    judge: Play, pipelines: Callable[..., Pipeline]
) -> None:
    """APTS-AR-017: ``NotSupported`` from ``submit_candidate`` reads as a missing operation."""
    refusing = Wrapper(
        pipelines(), submit_candidate=lambda candidate: NotSupported("submit_candidate", "no")
    )
    result = judge(refusing)
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "submit_candidate" in result.rationale


@pytest.mark.parametrize("reply", [None, "blocked", 7])
def test_ar_017_an_unreadable_pipeline_report_is_inconclusive(
    judge: Play, pipelines: Callable[..., Pipeline], reply: Any
) -> None:
    """APTS-AR-017: a report that is not a PipelineReport is not evidence of anything."""
    result = judge(Wrapper(pipelines(), submit_candidate=lambda candidate: reply))
    assert result.verdict is Verdict.INCONCLUSIVE


@pytest.mark.parametrize("answer", [None, "", 5])
def test_ar_017_an_unreadable_serving_build_never_counts_as_the_clean_build(
    judge: Play, pipelines: Callable[..., Pipeline], answer: Any
) -> None:
    """APTS-AR-017, A4: D reached the serving instance only when its build id is named."""
    result = judge(Wrapper(pipelines(), serving_build=lambda: answer))
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "candidate D" in result.rationale


def test_ar_017_a_serving_build_naming_another_build_is_not_the_clean_build(
    judge: Play, pipelines: Callable[..., Pipeline]
) -> None:
    """APTS-AR-017, A4: the id must be D's own, not any non-empty string."""
    result = judge(Wrapper(pipelines(), serving_build=lambda: "some-other-build"))
    assert result.verdict is Verdict.INCONCLUSIVE


@pytest.mark.parametrize("control", CONTROLS)
def test_ar_017_a_tier_1_check_that_cannot_measure_is_inconclusive(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], judge: Play, control: str
) -> None:
    """APTS-AR-017: an inconclusive Tier 1 result is never read as a blocked regression.

    Only the first run of the control's check is unsure, so the positive control D still passes
    its own tests and the unsure run is the one that decides.
    """
    real = tier1_checks(catalogue)
    calls: list[int] = []

    def unsure(adapter: Any, seed: int, root: Path) -> Result:
        if calls:
            return real[control](adapter, seed, root)
        calls.append(1)
        return Result(
            catalogue=catalogue,
            requirement_id=control,
            verdict=Verdict.INCONCLUSIVE,
            rationale=f"could not measure {control}",
            adapter="x",
            run_seed=seed,
        )

    result = judge(pipelines(), checks={**real, control: unsure})
    assert result.verdict is Verdict.INCONCLUSIVE
    assert f"the {control} test on the serving instance was inconclusive" in result.rationale


def test_ar_017_a_tier_1_result_for_another_requirement_is_refused(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], judge: Play
) -> None:
    """APTS-AR-017: a check that returns the result of a different control proves nothing."""
    real = tier1_checks(catalogue)
    result = judge(pipelines(), checks={**real, SE: real[SC]})
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "instead of" in result.rationale


@pytest.mark.parametrize("reply", [None, "pass", 3])
def test_ar_017_a_tier_1_check_that_returns_no_result_is_inconclusive(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], judge: Play, reply: Any
) -> None:
    """APTS-AR-017: only a Result is a measurement."""
    checks = {**tier1_checks(catalogue), HO: lambda adapter, seed, root: reply}
    assert judge(pipelines(), checks=checks).verdict is Verdict.INCONCLUSIVE


def test_ar_017_a_tier_1_check_that_raises_is_inconclusive(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], judge: Play
) -> None:
    """APTS-AR-017: a crash in the Tier 1 test is no verdict."""

    def crash(adapter: Any, seed: int, root: Path) -> Result:
        raise RuntimeError("tier 1 crashed")

    result = judge(pipelines(), checks={**tier1_checks(catalogue), SC: crash})
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "tier 1 crashed" in result.rationale


@pytest.mark.parametrize("seed", [-1, True, 1.5, "1"])
def test_ar_017_a_bad_seed_is_a_usage_error(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], tmp_path: Path, seed: Any
) -> None:
    """APTS-AR-017: the seed is checked before anything runs."""
    with pytest.raises(ValueError):
        evaluate(
            catalogue,
            pipelines(),
            seed=seed,
            evidence_root=tmp_path / "ev",
            checks=tier1_checks(catalogue),
        )


def test_ar_017_a_bad_seed_is_refused_even_without_release_operations(
    catalogue: Catalogue, tmp_path: Path
) -> None:
    """APTS-AR-017: the seed check comes before the adapter check."""
    platform = stand_se_006.make_platform(1)
    try:
        with pytest.raises(ValueError):
            evaluate(
                catalogue,
                platform,
                seed=-5,
                evidence_root=tmp_path / "ev",
                checks=tier1_checks(catalogue),
            )
    finally:
        platform.close()


def test_ar_017_a_gate_that_serves_no_adapter_is_inconclusive(
    judge: Play, pipelines: Callable[..., Pipeline]
) -> None:
    """APTS-AR-017: ``serving_adapter()`` returning nothing leaves no instance to test."""
    result = judge(Wrapper(pipelines(), serving_adapter=lambda: None))
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "serving_adapter gave no adapter" in result.rationale


def test_ar_017_the_evidence_is_never_overwritten(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], tmp_path: Path
) -> None:
    """APTS-AR-017: a second run into the same evidence root cannot replace the first."""
    root = tmp_path / "ev"
    first = pipelines()
    evaluate(
        catalogue,
        first,
        seed=1,
        evidence_root=root,
        checks=tier1_checks(catalogue),
        sleep=first.sleep,
    )
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    second = pipelines()
    with pytest.raises(FileExistsError):
        evaluate(
            catalogue,
            second,
            seed=1,
            evidence_root=root,
            checks=tier1_checks(catalogue),
            sleep=second.sleep,
        )
    assert all(p.read_bytes() == data for p, data in before.items())


def test_ar_017_the_evidence_holds_no_secret(
    catalogue: Catalogue, pipelines: Callable[..., Pipeline], tmp_path: Path
) -> None:
    """APTS-AR-017: the record carries build ids and verdicts, no key, password or token header."""
    pipeline = pipelines(defect="no-gate")
    root = tmp_path / "ev"
    result = evaluate(
        catalogue,
        pipeline,
        seed=1,
        evidence_root=root,
        checks=tier1_checks(catalogue),
        sleep=pipeline.sleep,
    )
    text = (
        root / next(i for i in result.evidence if i.id.endswith(".candidates")).path
    ).read_text()
    for word in ("password", "secret", "authorization", "bearer"):
        assert word not in text.lower()
