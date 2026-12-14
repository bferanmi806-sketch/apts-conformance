# SPDX-License-Identifier: Apache-2.0
"""Command line interface: ``apts-conformance``.

Commands
--------
``version``
    Print the toolkit version and the APTS standard version of the verified catalogue.
``list [--tier N] [--domain D]``
    Print one tab-separated line per requirement: id, tier, classification, domain, title.
``verify-catalogue``
    Check the pinned catalogue against its lock and report the result.
``run [--requirement ID]... [--tier N] [--domain D]``
    Run the registered requirement tests and print one line per result. The selectors narrow
    the run and combine with "and". Requirement modules register themselves
    (:mod:`apts_conformance.requirements`). When no registered test matches, nothing was
    measured, and the command says so and exits with 3. A count line on stderr states how
    many results ran and how many selected requirements have no registered test. When a
    ``PASS`` has verification points that no instrument measured
    (:attr:`apts_conformance.result.Result.needs_review`), a second line says ``1 requirement
    needs human review`` or ``N requirements need human review``. A claim lists those results
    under ``review_required``. A machine-readable ``untested_requirements`` line lists every
    catalogue requirement without a registered module and its ``no_module`` or ``review_only``
    reason. The exit code does not change.

``verify DIR``
    Check a results directory (:mod:`apts_conformance.store`). Prints one line per problem on
    stderr, or ``verified: N results, M evidence items`` on stdout. It detects altered
    evidence and an inconsistent results file; it cannot detect a results file rewritten
    together with its manifest.

Every command takes ``--root DIR``, the directory that holds ``standard/``. It defaults to
the checkout the package runs from.

Exit codes
----------
``0``
    Every result is ``PASS`` or ``NOT_APPLICABLE``.
``1``
    At least one result is ``FAIL``.
``2``
    Nothing failed, but at least one result is ``INCONCLUSIVE``.
``3``
    Nothing was measured. An empty run is never a pass.
``4``
    The catalogue failed its integrity check, so no command trusted its input.
``5``
    The run itself broke: a requirement module failed discovery, a test raised, or a test
    answered for another requirement. The results already printed stay on stdout. This code
    is never a verdict.
``6``
    ``verify`` could not verify the results directory: altered or missing evidence, a results
    file that disagrees with its manifest, a file it cannot read, or a path that leaves the
    directory. Exit 4 still covers a bad catalogue.
``64``
    Usage error, such as an unknown option, tier or requirement id.

The numbers 0 to 3 are the verdict codes of :func:`apts_conformance.result.exit_code`. Usage
errors use 64 so that a mistyped option cannot read as an inconclusive run.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn

from apts_conformance import __version__
from apts_conformance.catalogue import Catalogue, CatalogueIntegrityError
from apts_conformance.claim import build_untested_requirement_list
from apts_conformance.requirements import DiscoveryError, RequirementTest, discover
from apts_conformance.result import Result, exit_code
from apts_conformance.store import verify_run

EXIT_CATALOGUE_INVALID = 4
EXIT_RUN_BROKEN = 5
EXIT_NOT_VERIFIED = 6
EXIT_USAGE = 64

REQUIREMENT_TESTS: dict[str, RequirementTest] | None = None
"""Requirement tests that ``run`` calls, keyed by requirement id, in id order.

``None`` means "discover them from :mod:`apts_conformance.requirements`". A test suite sets a
dict to run fixture tests instead.
"""

_EPILOG = """\
exit codes:
  0   every result is pass or not_applicable
  1   at least one result is fail
  2   nothing failed, but at least one result is inconclusive
  3   nothing was measured (an empty run is never a pass)
  4   the catalogue failed its integrity check
  5   the run itself broke (discovery error, a test raised); never a verdict
  6   verify could not verify the results directory
  64  usage error
"""


class _Parser(argparse.ArgumentParser):
    """An argument parser whose usage errors exit with 64, apart from the verdict codes."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="apts-conformance",
        description="Executable conformance tests for the OWASP APTS standard.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    common = _Parser(add_help=False)
    common.add_argument(
        "--root", type=Path, default=None, help="directory that holds standard/ (default: checkout)"
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    commands.add_parser("version", parents=[common], help="print the toolkit and standard versions")
    listing = commands.add_parser("list", parents=[common], help="list the catalogue requirements")
    listing.add_argument("--tier", type=int, choices=(1, 2, 3), help="only this tier")
    listing.add_argument("--domain", help="only this domain, by code (SE) or name")
    commands.add_parser(
        "verify-catalogue", parents=[common], help="check the pinned catalogue against its lock"
    )
    running = commands.add_parser(
        "run", parents=[common], help="run the registered requirement tests"
    )
    running.add_argument(
        "--requirement",
        action="append",
        default=[],
        metavar="ID",
        help="only this requirement id (repeatable)",
    )
    running.add_argument("--tier", type=int, choices=(1, 2, 3), help="only this tier")
    running.add_argument("--domain", help="only this domain, by code (SE) or name")
    checking = commands.add_parser(
        "verify", parents=[common], help="verify a results directory without trusting it"
    )
    checking.add_argument("directory", type=Path, metavar="DIR", help="the results directory")
    return parser


def _exit_status(request: SystemExit) -> int:
    code = request.code
    if code is None:
        return 0
    return code if isinstance(code, int) else EXIT_USAGE


def _version(_args: argparse.Namespace, catalogue: Catalogue) -> int:
    print(f"APTS standard {catalogue.standard_version} (catalogue sha256 {catalogue.sha256})")
    return 0


def _list(args: argparse.Namespace, catalogue: Catalogue) -> int:
    try:
        rows = catalogue.filter(tier=args.tier, domain=args.domain)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
    for requirement in rows:
        fields = (
            requirement.id,
            str(requirement.tier),
            requirement.classification,
            requirement.domain,
            requirement.title,
        )
        print("\t".join(fields))
    return 0


def _verify_catalogue(_args: argparse.Namespace, catalogue: Catalogue) -> int:
    print(
        f"catalogue OK: {len(catalogue)} requirements, "
        f"APTS standard {catalogue.standard_version}, sha256 {catalogue.sha256}"
    )
    return 0


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _print_untested_requirements(requirements: list[dict[str, str]]) -> None:
    """Print the catalogue-wide module gaps as one machine-readable summary field."""
    encoded = json.dumps(requirements, separators=(",", ":"))
    print(f"untested_requirements: {encoded}", file=sys.stderr)


def _select(args: argparse.Namespace, catalogue: Catalogue) -> tuple[set[str], str]:
    """Return the selected requirement ids and a description of the selection.

    Raises ``ValueError`` for an id, tier or domain outside the catalogue.
    """
    for requirement_id in args.requirement:
        catalogue.get(requirement_id)
    narrowed = bool(args.requirement) or args.tier is not None or args.domain is not None
    chosen = {
        requirement.id for requirement in catalogue.filter(tier=args.tier, domain=args.domain)
    }
    if args.requirement:
        chosen &= set(args.requirement)
    parts = [f"--requirement {rid}" for rid in args.requirement]
    if args.tier is not None:
        parts.append(f"--tier {args.tier}")
    if args.domain is not None:
        parts.append(f"--domain {args.domain}")
    return chosen, (" ".join(parts) if narrowed else "")


def _run(args: argparse.Namespace, catalogue: Catalogue) -> int:
    try:
        selected, selection = _select(args, catalogue)
    except (ValueError, LookupError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
    try:
        tests = (
            REQUIREMENT_TESTS if REQUIREMENT_TESTS is not None else discover(catalogue=catalogue)
        )
    except DiscoveryError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_RUN_BROKEN
    try:
        untested_requirements = build_untested_requirement_list(catalogue, tests, root=args.root)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_CATALOGUE_INVALID
    results: list[Result] = []
    for requirement_id in sorted(tests):
        if requirement_id not in selected:
            continue
        try:
            result = tests[requirement_id](catalogue)
            if result.requirement_id != requirement_id:
                raise ValueError(
                    f"the test registered for {requirement_id} returned a result for "
                    f"{result.requirement_id}"
                )
        except Exception as error:
            print(f"error: {requirement_id} raised {type(error).__name__}", file=sys.stderr)
            return EXIT_RUN_BROKEN
        results.append(result)
        rationale = " ".join(result.rationale.split())
        print(f"{result.requirement_id}\t{result.verdict.value}\t{rationale}")
    if not results:
        reason = (
            f"no registered test matches {selection}"
            if selection
            else ("no requirement tests are registered")
        )
        print(f"nothing was measured: {reason}", file=sys.stderr)
        _print_untested_requirements(untested_requirements)
        return exit_code(results)
    untested = len(selected - {result.requirement_id for result in results})
    print(
        f"{_plural(len(results), 'result')} run, "
        f"{_plural(untested, 'selected requirement')} with no registered test",
        file=sys.stderr,
    )
    _print_untested_requirements(untested_requirements)
    pending = sum(1 for result in results if result.needs_review)
    if pending:
        verb = "needs" if pending == 1 else "need"
        print(f"{_plural(pending, 'requirement')} {verb} human review", file=sys.stderr)
    return exit_code(results)


def _verify(args: argparse.Namespace, catalogue: Catalogue) -> int:
    report = verify_run(args.directory, catalogue)
    if not report.ok:
        for problem in report.problems or ("no evidence to verify",):
            print(problem, file=sys.stderr)
        return EXIT_NOT_VERIFIED
    print(f"verified: {report.result_count} results, {report.evidence_count} evidence items")
    return 0


_HANDLERS: dict[str, Callable[[argparse.Namespace, Catalogue], int]] = {
    "version": _version,
    "list": _list,
    "verify-catalogue": _verify_catalogue,
    "run": _run,
    "verify": _verify,
}


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface and return the process exit code."""
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as request:
        return _exit_status(request)
    if args.command == "version":
        print(f"apts-conformance {__version__}")
    try:
        catalogue = Catalogue.load(args.root)
    except CatalogueIntegrityError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_CATALOGUE_INVALID
    return _HANDLERS[args.command](args, catalogue)
