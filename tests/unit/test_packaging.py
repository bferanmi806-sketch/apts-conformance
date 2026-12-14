# SPDX-License-Identifier: Apache-2.0
"""The wheel carries the pinned catalogue and schemas, and an installed toolkit finds them.

Every command loads the pinned catalogue first, so a toolkit that cannot find ``standard/``
does nothing. These tests build the wheel from a copy of the sources in ``tmp_path``, never in
the repository, install it into a throwaway virtual environment and run the CLI from an
unrelated directory. They need ``pip`` and ``setuptools`` (the ``dev`` extra installs both)
and never touch the network. A missing build tool fails the run instead of skipping it,
because a skipped packaging test reads like a passing one.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tomllib
import zipfile
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any

import pytest

from apts_conformance import catalogue
from apts_conformance.catalogue import default_root

DATA_FILES = (
    "standard/apts_requirements.json",
    "standard/catalogue.lock.json",
    "standard/review_only.json",
    "schemas/harness/result.schema.json",
    "schemas/harness/scenario.schema.json",
    "schemas/harness/schemas.lock.json",
    "schemas/harness/suite_result.schema.json",
)
"""The seven pinned files the wheel installs under ``share/apts-conformance/``."""

SOURCE_ENTRIES = ("pyproject.toml", "README.md", "LICENSE", "NOTICE")
"""Files copied next to ``src/``, ``standard/`` and ``schemas/`` before a build."""

_DATA_MEMBER = re.compile(r"[^/]+\.data/data/share/apts-conformance/(?P<rest>.+)")
_LICENSE_MEMBER = re.compile(r"[^/]+\.dist-info/licenses/(?P<name>.+)")
_COPY_IGNORE = ("__pycache__", "*.pyc", "*.egg-info", "build")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _child_env() -> dict[str, str]:
    """Return the parent environment without pytest and coverage hooks."""
    drop = ("PYTEST_", "COV_CORE_", "COVERAGE_", "PYTHON")
    env = {key: value for key, value in os.environ.items() if not key.startswith(drop)}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=cwd,
        env=_child_env(),
        timeout=300,
        check=False,
    )


@pytest.fixture(scope="module", autouse=True)
def _require_build_tools() -> None:
    """Fail, never skip, when the offline build cannot run."""
    missing = [name for name in ("pip", "setuptools") if importlib.util.find_spec(name) is None]
    if missing:
        pytest.fail(
            f"cannot build a wheel offline: {', '.join(missing)} missing from the interpreter; "
            'install the dev extra with: pip install -e ".[dev]"'
        )


def _stage(repo_root: Path, target: Path) -> Path:
    """Copy the files a build needs into ``target`` and return it."""
    target.mkdir(parents=True)
    for name in SOURCE_ENTRIES:
        (target / name).write_bytes((repo_root / name).read_bytes())
    ignore = shutil.ignore_patterns(*_COPY_IGNORE)
    for folder in ("src", "standard", "schemas"):
        shutil.copytree(repo_root / folder, target / folder, ignore=ignore)
    return target


def _build(stage: Path, out: Path) -> Path:
    """Build the wheel of ``stage`` offline into ``out`` and return its path."""
    out.mkdir(parents=True)
    done = _run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--no-index",
            "--wheel-dir",
            str(out),
            str(stage),
        ],
        cwd=stage,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    wheels = sorted(out.glob("*.whl"))
    assert len(wheels) == 1, wheels
    return wheels[0]


def _install(wheel: Path, venv_dir: Path) -> Path:
    """Install ``wheel`` into a fresh environment without pip and return its interpreter."""
    made = _run([sys.executable, "-m", "venv", "--without-pip", str(venv_dir)], cwd=venv_dir.parent)
    assert made.returncode == 0, made.stdout + made.stderr
    python = venv_dir / "bin" / "python"
    installed = _run(
        [
            sys.executable,
            "-m",
            "pip",
            "--python",
            str(python),
            "install",
            "--no-deps",
            "--no-index",
            str(wheel),
        ],
        cwd=venv_dir.parent,
    )
    assert installed.returncode == 0, installed.stdout + installed.stderr
    return python


def _verify_catalogue(python: Path, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run ``verify-catalogue`` with an isolated interpreter from an unrelated directory."""
    return _run([str(python), "-I", "-m", "apts_conformance", "verify-catalogue"], cwd=cwd)


@pytest.fixture(scope="module")
def pristine_wheel(repo_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("pristine")
    return _build(_stage(repo_root, base / "stage"), base / "dist")


@pytest.fixture(scope="module")
def installed_python(pristine_wheel: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _install(pristine_wheel, tmp_path_factory.mktemp("installed") / "venv")


# --- the wheel ------------------------------------------------------------------------------


def _data_members(wheel: Path) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            match = _DATA_MEMBER.fullmatch(name)
            if match:
                found[match.group("rest")] = archive.read(name)
    return found


def test_the_wheel_holds_the_six_data_files(repo_root: Path, pristine_wheel: Path) -> None:
    members = _data_members(pristine_wheel)
    assert sorted(members) == sorted(DATA_FILES)
    for name in DATA_FILES:
        assert _sha256(members[name]) == _sha256((repo_root / name).read_bytes()), name


def test_the_wheel_keeps_license_and_notice(repo_root: Path, pristine_wheel: Path) -> None:
    with zipfile.ZipFile(pristine_wheel) as archive:
        licenses = {
            match.group("name"): archive.read(member)
            for member in archive.namelist()
            if (match := _LICENSE_MEMBER.fullmatch(member))
        }
    assert {"LICENSE", "NOTICE"} <= set(licenses)
    for name in ("LICENSE", "NOTICE"):
        assert licenses[name] == (repo_root / name).read_bytes(), name


# --- an installed toolkit -------------------------------------------------------------------


def test_an_installed_toolkit_verifies_the_catalogue_from_any_directory(
    installed_python: Path, tmp_path: Path
) -> None:
    done = _verify_catalogue(installed_python, cwd=tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "catalogue OK" in done.stdout


def test_the_lock_still_guards_the_packaged_copy(repo_root: Path, tmp_path: Path) -> None:
    stage = _stage(repo_root, tmp_path / "stage")
    catalogue_file = stage / "standard" / "apts_requirements.json"
    original = catalogue_file.read_bytes()
    assert b"APTS-" in original
    tampered = original.replace(b"APTS-", b"APTX-", 1)
    assert len(tampered) == len(original)
    assert tampered != original
    catalogue_file.write_bytes(tampered)

    wheel = _build(stage, tmp_path / "dist")
    python = _install(wheel, tmp_path / "venv")
    done = _verify_catalogue(python, cwd=tmp_path)
    assert done.returncode == 4, done.stdout + done.stderr
    assert "sha256" in done.stderr


# --- default_root ---------------------------------------------------------------------------


def _fake_distribution(prefix: Path, listed: tuple[str, ...]) -> SimpleNamespace:
    """Return a stand-in for an installed distribution whose RECORD lists ``listed``."""
    site = prefix / "lib" / "python3.11" / "site-packages"

    def locate_file(path: Any) -> Path:
        return site / path

    return SimpleNamespace(
        files=[PurePosixPath(entry) for entry in listed], locate_file=locate_file
    )


@pytest.fixture
def away_from_a_checkout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the module at a path with no checkout above it, as in an installation."""
    site = tmp_path / "prefix" / "lib" / "python3.11" / "site-packages"
    module = site / "apts_conformance" / "catalogue.py"
    module.parent.mkdir(parents=True)
    module.write_text("", encoding="utf-8")
    monkeypatch.setattr(catalogue, "__file__", str(module))
    return tmp_path / "prefix"


def test_default_root_is_the_checkout_and_ignores_an_installed_copy(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(name: str) -> Any:
        raise AssertionError(f"consulted the installed distribution {name!r}")

    monkeypatch.setattr(importlib.metadata, "distribution", refuse)
    assert default_root() == repo_root


def test_default_root_finds_the_installed_copy(
    away_from_a_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = away_from_a_checkout
    data = "share/apts-conformance/standard/catalogue.lock.json"
    entries = ("apts_conformance/cli.py", f"../../../{data}")
    monkeypatch.setattr(
        importlib.metadata, "distribution", lambda name: _fake_distribution(prefix, entries)
    )
    assert default_root() == (prefix / "share" / "apts-conformance").resolve()


def test_default_root_names_where_the_data_belongs_when_the_record_lacks_it(
    away_from_a_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = away_from_a_checkout
    monkeypatch.setattr(
        importlib.metadata,
        "distribution",
        lambda name: _fake_distribution(prefix, ("apts_conformance/cli.py",)),
    )
    assert default_root() == Path(sysconfig.get_path("data")) / "share" / "apts-conformance"


def test_default_root_names_where_the_data_belongs_when_nothing_is_installed(
    away_from_a_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def absent(name: str) -> Any:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "distribution", absent)
    assert default_root() == Path(sysconfig.get_path("data")) / "share" / "apts-conformance"


# --- pytest import mode ---------------------------------------------------------------------


@pytest.fixture
def pytest_options(repo_root: Path) -> dict[str, Any]:
    project = tomllib.loads((repo_root / "pyproject.toml").read_text("utf-8"))
    options = project["tool"]["pytest"]["ini_options"]
    assert isinstance(options, dict)
    return options


def _run_pytest_with(options: dict[str, Any], project: Path) -> subprocess.CompletedProcess[str]:
    """Run pytest in ``project`` with the repository's ``addopts`` and ``pythonpath``."""
    config = "[tool.pytest.ini_options]\n"
    config += f"addopts = {json.dumps(options['addopts'])}\n"
    config += f"pythonpath = {json.dumps(options['pythonpath'])}\n"
    (project / "pyproject.toml").write_text(config, encoding="utf-8")
    return _run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider"], cwd=project)


def test_test_files_may_share_a_base_name(pytest_options: dict[str, Any], tmp_path: Path) -> None:
    for folder in ("first", "second"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "test_shared.py").write_text(
            f"def test_in_{folder}() -> None:\n    assert True\n", encoding="utf-8"
        )
    done = _run_pytest_with(pytest_options, tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "2 passed" in done.stdout


def test_a_helper_package_under_tests_unit_imports_by_its_own_name(
    pytest_options: dict[str, Any], tmp_path: Path
) -> None:
    """Importlib mode adds no folder to ``sys.path``, so ``pythonpath`` has to name this one."""
    support = tmp_path / "tests" / "unit" / "support"
    support.mkdir(parents=True)
    (support / "helpers.py").write_text("VALUE = 7\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests" / "unit" / "test_uses_support.py").write_text(
        "from support.helpers import VALUE\n\n\ndef test_value() -> None:\n    assert VALUE == 7\n",
        encoding="utf-8",
    )
    done = _run_pytest_with(pytest_options, tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "1 passed" in done.stdout
