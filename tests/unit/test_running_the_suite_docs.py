from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parents[2]
GUIDE = ROOT / "docs" / "running-the-suite.md"


def test_running_the_suite_guide_covers_the_supported_run_and_verification_flow() -> None:
    assert GUIDE.is_file(), "docs/running-the-suite.md must exist"
    text = GUIDE.read_text(encoding="utf-8")
    lower = text.lower()

    assert "logfileadapter" in lower
    assert "run directory" in lower
    assert "review_required" in text
    assert "inconclusive_requirements" in text
    assert "an inconclusive result is not a pass" in lower
    assert "apts-conformance verify" in lower
    assert "expected output" in lower
    assert (
        'replace `PlatformInfo("Stand-in example", "0.1.0")` '
        "with the actual platform name and version"
    ) in text

    for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text):
        if target.startswith(("https://", "http://", "#")):
            continue
        destination = (GUIDE.parent / target.split("#", maxsplit=1)[0]).resolve()
        assert destination.is_file(), f"guide link does not point to a file: {target}"
