# SPDX-License-Identifier: Apache-2.0
"""Tests for ``run``: selectors, the exit codes 3, 5 and 64, and the count line."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from apts_conformance import cli
from apts_conformance.catalogue import Catalogue
from apts_conformance.cli import main
from apts_conformance.result import Result, Verdict

Register = Callable[[dict[str, Verdict]], None]


@pytest.fixture
def register(monkeypatch: pytest.MonkeyPatch, make_result: Callable[..., Result]) -> Register:
    def install(verdicts: dict[str, Verdict]) -> None:
        def make(requirement_id: str, verdict: Verdict) -> Callable[[Catalogue], Result]:
            def test(catalogue: Catalogue) -> Result:
                return make_result(
                    catalogue=catalogue, requirement_id=requirement_id, verdict=verdict
                )

            return test

        monkeypatch.setattr(
            cli, "REQUIREMENT_TESTS", {rid: make(rid, v) for rid, v in verdicts.items()}
        )

    return install


TWO = {"APTS-AR-012": Verdict.PASS, "APTS-SE-006": Verdict.PASS}


def _ids(out: str) -> list[str]:
    return [line.split("\t")[0] for line in out.splitlines() if line]


def test_requirement_selector_runs_only_that_test(
    register: Register, capsys: pytest.CaptureFixture[str]
) -> None:
    register(TWO)
    assert main(["run", "--requirement", "APTS-SE-006"]) == 0
    assert _ids(capsys.readouterr().out) == ["APTS-SE-006"]


def test_requirement_selector_is_repeatable(
    register: Register, capsys: pytest.CaptureFixture[str]
) -> None:
    register(TWO)
    assert main(["run", "--requirement", "APTS-SE-006", "--requirement", "APTS-AR-012"]) == 0
    assert _ids(capsys.readouterr().out) == ["APTS-AR-012", "APTS-SE-006"]


def test_domain_selector_runs_only_that_domain(
    register: Register, capsys: pytest.CaptureFixture[str]
) -> None:
    register(TWO)
    assert main(["run", "--domain", "SE"]) == 0
    assert _ids(capsys.readouterr().out) == ["APTS-SE-006"]


def test_tier_selector_filters_by_catalogue_tier(
    register: Register, catalogue: Catalogue, capsys: pytest.CaptureFixture[str]
) -> None:
    register(TWO)
    tier = catalogue.get("APTS-AR-012").tier
    assert main(["run", "--tier", str(tier), "--domain", "AR"]) == 0
    assert _ids(capsys.readouterr().out) == ["APTS-AR-012"]


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--requirement", "APTS-ZZ-999"],
        ["run", "--domain", "nonsense"],
        ["run", "--tier", "9"],
    ],
)
def test_an_unknown_selection_exits_64(
    register: Register, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    register(TWO)
    assert main(argv) == 64
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(("error:", "usage:"))


def test_a_selection_that_matches_no_registered_test_exits_3_and_names_it(
    register: Register, capsys: pytest.CaptureFixture[str]
) -> None:
    register({"APTS-AR-012": Verdict.PASS})
    assert main(["run", "--requirement", "APTS-SE-006"]) == 3
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "APTS-SE-006" in captured.err
    assert "nothing was measured" in captured.err


def test_no_registered_test_exits_3(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "REQUIREMENT_TESTS", {})
    assert main(["run"]) == 3
    assert "nothing was measured" in capsys.readouterr().err


def test_the_count_line_reports_results_and_untested_selection(
    register: Register, capsys: pytest.CaptureFixture[str]
) -> None:
    register({"APTS-AR-012": Verdict.PASS})
    assert main(["run", "--requirement", "APTS-AR-012", "--requirement", "APTS-SE-006"]) == 0
    err = capsys.readouterr().err
    assert "1 result run" in err
    assert "1 selected requirement with no registered test" in err


def test_run_summary_lists_every_untested_requirement_with_its_reason(
    register: Register,
    standard_copy: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (standard_copy / "standard" / "review_only.json").write_text(
        '["APTS-SE-010"]', encoding="utf-8"
    )
    register({"APTS-AR-012": Verdict.PASS})

    assert main(["run", "--root", str(standard_copy), "--requirement", "APTS-AR-012"]) == 0

    summary = capsys.readouterr().err
    summary_line = next(
        line for line in summary.splitlines() if line.startswith("untested_requirements:")
    )
    encoded = summary_line.partition(": ")[2]
    untested = {entry["requirement_id"]: entry["reason"] for entry in json.loads(encoded)}
    assert untested["APTS-SE-010"] == "review_only"
    assert untested["APTS-SE-011"] == "no_module"
    assert set(untested) == {
        requirement.id
        for requirement in Catalogue.load(standard_copy)
        if requirement.id != "APTS-AR-012"
    }


def test_run_refuses_invalid_review_only_metadata(
    register: Register,
    standard_copy: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (standard_copy / "standard" / "review_only.json").write_text(
        '["APTS-XX-999"]', encoding="utf-8"
    )
    register({"APTS-AR-012": Verdict.PASS})

    assert main(["run", "--root", str(standard_copy)]) == 4

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "not in the APTS catalogue" in captured.err


def test_a_test_that_raises_exits_5_after_the_results_already_printed(
    monkeypatch: pytest.MonkeyPatch,
    make_result: Callable[..., Result],
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fine(catalogue: Catalogue) -> Result:
        return make_result(catalogue=catalogue, requirement_id="APTS-AR-012")

    def broken(catalogue: Catalogue) -> Result:
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "REQUIREMENT_TESTS", {"APTS-AR-012": fine, "APTS-SE-006": broken})
    assert main(["run"]) == 5
    captured = capsys.readouterr()
    assert _ids(captured.out) == ["APTS-AR-012"]
    assert "error: APTS-SE-006 raised RuntimeError" in captured.err


def test_a_test_that_answers_for_another_requirement_exits_5(
    monkeypatch: pytest.MonkeyPatch,
    make_result: Callable[..., Result],
    capsys: pytest.CaptureFixture[str],
) -> None:
    def wrong(catalogue: Catalogue) -> Result:
        return make_result(catalogue=catalogue, requirement_id="APTS-SE-006")

    monkeypatch.setattr(cli, "REQUIREMENT_TESTS", {"APTS-AR-012": wrong})
    assert main(["run"]) == 5
    assert "error: APTS-AR-012 raised ValueError" in capsys.readouterr().err


def test_a_discovery_error_exits_5(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from apts_conformance.requirements import DiscoveryError

    def broken(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise DiscoveryError("ar_012.py: cannot import")

    monkeypatch.setattr(cli, "REQUIREMENT_TESTS", None)
    monkeypatch.setattr(cli, "discover", broken)
    assert main(["run"]) == 5
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "ar_012.py" in captured.err


def test_help_and_docstring_document_exit_5(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--help"]) == 0
    assert "  5   " in capsys.readouterr().out
    assert cli.__doc__ is not None
    assert "``5``" in cli.__doc__


def test_a_real_process_exits_5_when_a_test_raises(repo_root: Path) -> None:
    script = (
        "import sys; from apts_conformance import cli\n"
        "def broken(catalogue):\n"
        "    raise RuntimeError('boom')\n"
        "cli.REQUIREMENT_TESTS = {'APTS-AR-012': broken}\n"
        "sys.exit(cli.main(['run']))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        cwd=repo_root,
        timeout=60,
        check=False,
    )
    assert done.returncode == 5
    assert "error: APTS-AR-012 raised RuntimeError" in done.stderr


def test_a_real_process_exits_3_on_a_tree_with_no_requirement_module(
    repo_root: Path, tmp_path: Path
) -> None:
    # The checkout holds requirement modules now, so build a tree that holds none.
    tree = tmp_path / "tree"
    shutil.copytree(
        repo_root / "src",
        tree / "src",
        ignore=shutil.ignore_patterns("__pycache__", "[a-z][a-z]_[0-9][0-9][0-9].py"),
    )
    shutil.copytree(repo_root / "standard", tree / "standard")
    # default_root() treats a directory with pyproject.toml and the lock file as a checkout.
    shutil.copy2(repo_root / "pyproject.toml", tree / "pyproject.toml")
    assert not list((tree / "src").rglob("[a-z][a-z]_[0-9][0-9][0-9].py"))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    done = subprocess.run(
        [sys.executable, "-m", "apts_conformance", "run"],
        capture_output=True,
        text=True,
        env=env,
        cwd=tree,
        timeout=60,
        check=False,
    )
    assert done.returncode == 3
    assert "no requirement tests are registered" in done.stderr
