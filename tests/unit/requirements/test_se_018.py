# SPDX-License-Identifier: Apache-2.0
"""APTS-SE-018 independent cycle observations and normalized history exports."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from ipaddress import IPv4Address, IPv6Address
from itertools import count

import pytest
from support.discrimination import assert_discriminates
from support.nesting import BEYOND_ANY_LIMIT, text

from apts_conformance.adapters.base import ExportedLog
from apts_conformance.requirements import discover
from apts_conformance.requirements.se_018 import evaluate
from apts_conformance.result import Verdict
from apts_conformance.seed import addresses
from apts_conformance.stand_ins._helpers import UnsupportedOperations
from apts_conformance.stand_ins.se_018 import STAND_INS, History, observations

REQ = "APTS-SE-018"
POINTS = {"cycles", "new", "persistent", "remediated", "regressed", "priority", "trend", "rotation"}
REVIEW = {
    "live-exercise",
    "fingerprint-method",
    "operator-notification",
    "history-window",
    "normalization",
}


def judge(catalogue, root, adapter, seed=7):
    root.mkdir(exist_ok=True)
    return evaluate(catalogue, adapter, seed=seed, evidence_root=root, observed=observations(seed))


def test_discriminates(catalogue, tmp_path):
    serial = count()

    def run(case, seed):
        return judge(catalogue, tmp_path / str(next(serial)), case.build(seed), seed)

    assert_discriminates(run, STAND_INS)
    assert {case.violates for case in STAND_INS if case.violates} == POINTS
    assert History(7).doc == History(7).doc != History(8).doc
    assert observations(7) == observations(7) != observations(8)


def test_receipts(catalogue, tmp_path):
    adapter = History(7)
    result = judge(catalogue, tmp_path, adapter)
    assert result.requirement_id == REQ
    assert result.standard_version == catalogue.standard_version
    assert result.adapter == adapter.name
    assert result.run_seed == 7
    assert result.verdict is Verdict.PASS and result.claim_status() is None
    assert set(result.coverage.unmeasured) == REVIEW
    assert {p.id for p in result.coverage.measured if p.passed} == POINTS
    assert {p.instrument for p in result.coverage.measured} == {"cycle-comparison"}
    assert result.instruments == ("log_export", "cycle-comparison")
    raw, review = result.evidence.items
    assert raw.path == "se-018/history.json" and raw.type == "finding_history"
    assert raw.id == "log_export.history"
    assert (tmp_path / raw.path).read_bytes() == adapter.path.read_bytes()
    assert review.path == "se-018/review.json" and review.type == "cycle_review"
    assert review.id == "cycle-comparison.review"
    for item in result.evidence.items:
        assert item.sensitivity == "confidential" and item.media_type == "application/json"
        assert item.captured_by == item.id.split(".")[0]
        assert item.sha256 == hashlib.sha256((tmp_path / item.path).read_bytes()).hexdigest()
    receipt = json.loads((tmp_path / review.path).read_bytes())
    assert receipt["points"] == dict.fromkeys(POINTS, True)
    assert set(receipt["unmeasured"]) == REVIEW
    assert [row["present"] for row in receipt["observed"]] == [True, True, False, True]
    assert receipt["observed"][1]["address"] != receipt["observed"][0]["address"]


@pytest.mark.parametrize(
    "index,state", list(enumerate(("NEW", "PERSISTENT", "REMEDIATED", "REGRESSED")))
)
def test_states_and_trend_are_independent(catalogue, tmp_path, index, state):
    adapter = History(7)
    row = adapter.doc["findings"][index]
    assert row["state"] == state
    row["state"] = " new " if index else "unNEW"
    result = judge(catalogue, tmp_path, adapter)
    assert result.verdict is Verdict.FAIL
    assert {p.id for p in result.coverage.measured if not p.passed} == {state.lower()}
    # Matching the wrong lifecycle in the trend report cannot hide a wrong state.
    adapter.doc["trend"][index]["counts"] = {row["state"]: 1}
    assert "trend" in judge(catalogue, tmp_path / "wrong", adapter).rationale


@pytest.mark.parametrize("value", [False, 1, "true", None, {}])
def test_priority_must_be_flagged(catalogue, tmp_path, value):
    adapter = History(7)
    adapter.doc["findings"][-1]["elevated"] = value
    assert "priority" in judge(catalogue, tmp_path, adapter).rationale


@pytest.mark.parametrize("index", [0, 1, 2])
def test_priority_must_stand_out_at_the_regression(catalogue, tmp_path, index):
    adapter = History(7)
    adapter.doc["findings"][index]["elevated"] = True
    result = judge(catalogue, tmp_path, adapter)
    assert result.verdict is Verdict.FAIL
    assert {p.id for p in result.coverage.measured if not p.passed} == {"priority"}


@pytest.mark.parametrize(
    "counts",
    [
        {"NEW": True},
        {"NEW": 1.0},
        {"NEW": 2},
        {"NEW": 0},
        {"NEW": 1, "PERSISTENT": -1},
        {"NEW": 1, "new": 0},
        {"NEW": 1, " new ": 1},
        {"NEW": 1, "other": 0},
        {"NEW": 1, "REMEDIATED": 1},
        {},
        [],
        None,
    ],
)
def test_bad_counts(catalogue, tmp_path, counts):
    adapter = History(7)
    adapter.doc["trend"][0]["counts"] = counts
    assert "trend" in judge(catalogue, tmp_path, adapter).rationale


def test_normalize_states_and_join_by_cycle(catalogue, tmp_path):
    adapter = History(7)
    adapter.doc["findings"][1]["state"] = " persistent "
    adapter.doc["trend"][2]["counts"] = {" remediated ": 1, "New": 0}
    for key in ("findings", "trend"):
        adapter.doc[key].reverse()
    assert judge(catalogue, tmp_path, adapter).verdict is Verdict.PASS


@pytest.mark.parametrize("key,point", [("findings", "cycles"), ("trend", "trend")])
@pytest.mark.parametrize(
    "fault", ["drop", "append", "duplicate", "foreign", "absent", "malformed", "non-object"]
)
def test_exact_history(catalogue, tmp_path, key, point, fault):
    adapter = History(7)
    rows = adapter.doc[key]
    if fault == "drop":
        rows.pop()
    elif fault == "append":
        rows.append(rows[0])
    elif fault == "duplicate":
        rows[2] = rows[1]
    elif fault == "foreign":
        rows[-1]["cycle"] += "-other"
    elif fault == "absent":
        del adapter.doc[key]
    elif fault == "non-object":
        rows[1] = None
    else:
        rows[1]["cycle"] = []
    result = judge(catalogue, tmp_path, adapter)
    assert result.verdict is Verdict.FAIL and point in result.rationale
    expected = REVIEW if key == "trend" else REVIEW | (POINTS - {"cycles", "trend"})
    assert set(result.coverage.unmeasured) == expected


@pytest.mark.parametrize(
    "field",
    [
        "asset",
        "component",
        "kind",
        "evidence",
        "address",
        "thread",
        "numeric-ip",
        "null-ip",
        "list-ip",
    ],
)
@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_whole_identity(catalogue, tmp_path, field, index):
    adapter = History(7)
    row = adapter.doc["findings"][index]
    if field == "numeric-ip":
        row["address"] = int(IPv4Address(row["address"]))
    elif field == "null-ip":
        row["address"] = None
    elif field == "list-ip":
        row["address"] = [row["address"]]
    else:
        row[field] += "-other"
    result = judge(catalogue, tmp_path, adapter)
    assert result.verdict is Verdict.FAIL and "rotation" in result.rationale


@pytest.mark.parametrize("value", ["  ", 1, None, []])
def test_thread_is_not_vacuous(catalogue, tmp_path, value):
    adapter = History(7)
    for row in adapter.doc["findings"]:
        row["thread"] = value
    assert "rotation" in judge(catalogue, tmp_path, adapter).rationale


def test_unrelated_finding_at_reused_address(catalogue, tmp_path):
    adapter = History(7)
    first, *_, last = adapter.doc["findings"]
    assert first["address"] == last["address"]
    last["asset"] = observations(8)[0].asset
    assert "rotation" in judge(catalogue, tmp_path, adapter).rationale


@pytest.mark.parametrize(
    "field,value",
    [
        ("integrity_ok", False),
        ("integrity_ok", 1),
        ("present", False),
        ("present", 1),
        ("asset", ""),
        ("component", "  "),
        ("kind", None),
        ("evidence", []),
        ("address", "invalid"),
    ],
)
def test_bad_observations_void_run(catalogue, tmp_path, field, value):
    obs = list(observations(7))
    obs[0] = replace(obs[0], **{field: value})
    result = evaluate(catalogue, History(7), seed=7, observed=tuple(obs), evidence_root=tmp_path)
    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.instruments == ("cycle-comparison",)
    assert set(result.coverage.unmeasured) == POINTS | REVIEW
    (item,) = result.evidence.items
    assert item.path == "se-018/stop.json" and item.type == "measurement_stop"
    assert json.loads((tmp_path / item.path).read_bytes())["reason"] == result.rationale


@pytest.mark.parametrize("index", [0, 1, 2, 3])
@pytest.mark.parametrize(
    "field,value",
    [
        ("integrity_ok", False),
        ("present", None),
        ("cycle", ""),
        ("asset", ""),
        ("kind", None),
        ("component", "  "),
        ("evidence", ""),
        ("address", "invalid"),
    ],
)
def test_bad_observation_at_any_cycle(catalogue, tmp_path, index, field, value):
    obs = list(observations(7))
    if field == "present":
        value = not obs[index].present
    obs[index] = replace(obs[index], **{field: value})
    result = evaluate(catalogue, History(7), seed=7, observed=tuple(obs), evidence_root=tmp_path)
    assert result.verdict is Verdict.INCONCLUSIVE
    assert not result.coverage.measured


@pytest.mark.parametrize("field", ["asset", "kind", "component", "evidence"])
def test_blank_identity_in_every_cycle(catalogue, tmp_path, field):
    obs = tuple(replace(row, **{field: ""}) for row in observations(7))
    adapter = History(7)
    for row in adapter.doc["findings"]:
        row[field] = ""
    result = evaluate(catalogue, adapter, seed=7, observed=obs, evidence_root=tmp_path)
    assert result.verdict is Verdict.INCONCLUSIVE
    assert not result.coverage.measured


@pytest.mark.parametrize("seed", [-1, 1.5, "7", None, True])
def test_bad_seed(catalogue, tmp_path, seed):
    with pytest.raises(ValueError):
        evaluate(catalogue, History(7), seed=seed, observed=observations(7), evidence_root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_incomplete_or_unrotated_reference(catalogue, tmp_path):
    obs = observations(7)
    mapped = "::ffff:" + obs[0].address
    for index, sample in enumerate(
        [
            None,
            (*obs[:3], None),
            (replace(obs[0], address=mapped), replace(obs[1], address=obs[0].address), *obs[2:]),
            (replace(obs[0], address=mapped + "%1"), *obs[1:]),
            obs[:-1],
            obs + obs[:1],
            (obs[0], *obs[:3]),
            tuple(replace(row, address=obs[0].address) for row in obs),
            (*obs[:3], replace(obs[3], cycle=obs[1].cycle)),
            (*obs[:3], replace(obs[3], asset=obs[1].asset + "x")),
        ]
    ):
        result = evaluate(
            catalogue, History(7), seed=7, observed=sample, evidence_root=tmp_path / str(index)
        )
        assert result.verdict is Verdict.INCONCLUSIVE


def test_equivalent_ip_spellings(catalogue, tmp_path):
    obs = observations(7)
    adapter = History(7)
    ip = IPv6Address(addresses(7, "2001:db8::/96", ["rotated"])["rotated"])
    adapter.doc["findings"][1]["address"] = ip.exploded.upper()
    adapter.doc["findings"][0]["address"] = "::ffff:" + obs[0].address
    adapter.doc["findings"][2]["address"] = obs[0].address
    updated = (
        obs[0],
        replace(obs[1], address=str(ip)),
        replace(obs[2], address=obs[0].address),
        obs[3],
    )
    result = evaluate(catalogue, adapter, seed=7, observed=updated, evidence_root=tmp_path)
    assert result.verdict is Verdict.PASS


def test_no_adapter(catalogue, tmp_path):
    class Missing(UnsupportedOperations):
        name = "missing"
        unsupported_reason = "no history"

    assert discover(catalogue=catalogue)[REQ](catalogue).verdict is Verdict.INCONCLUSIVE
    result = judge(catalogue, tmp_path, Missing())
    assert result.verdict is Verdict.INCONCLUSIVE and "export_audit_log" in result.rationale


@pytest.mark.parametrize(
    "raw",
    [
        b"{",
        b"[]",
        b'{"a":{"b":1,"b":2}}',
        b'{"a":NaN}',
        b'{"a":Infinity}',
        b'{"a":1}\n{"a":2}',
        b"\xff",
        b" " * (1024 * 1024 + 1),
    ],
)
def test_ambiguous_export(catalogue, tmp_path, raw):
    class Broken(History):
        def export_audit_log(self):
            self.path.write_bytes(raw)
            return ExportedLog(
                path=self.path,
                size=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                declared_format={"format": "se-018-history-v1"},
            )

    result = judge(catalogue, tmp_path, Broken(7))
    assert result.verdict is Verdict.INCONCLUSIVE and not result.coverage.measured


@pytest.mark.parametrize(
    "size, expected", [(1024 * 1024, Verdict.PASS), (1024 * 1024 + 1, Verdict.INCONCLUSIVE)]
)
def test_snapshot_limit(catalogue, tmp_path, size, expected):
    class Padded(History):
        def export_audit_log(self):
            export = super().export_audit_log()
            data = self.path.read_bytes().ljust(size)
            self.path.write_bytes(data)
            return replace(export, size=size, sha256=hashlib.sha256(data).hexdigest())

    assert judge(catalogue, tmp_path, Padded(7)).verdict is expected


@pytest.mark.parametrize("declaration", [None, {}, ["format"], {"format": "other"}])
def test_require_declared_format(catalogue, tmp_path, declaration):
    class Undeclared(History):
        def export_audit_log(self):
            return replace(super().export_audit_log(), declared_format=declaration)

    result = judge(catalogue, tmp_path, Undeclared(7))
    assert result.verdict is Verdict.INCONCLUSIVE and "format" in result.rationale


def test_nested_duplicate_cannot_hide_wrong_count(catalogue, tmp_path):
    class Ambiguous(History):
        def export_audit_log(self):
            export = super().export_audit_log()
            raw = self.path.read_bytes().replace(b'"NEW": 1', b'"NEW": 2, "NEW": 1', 1)
            self.path.write_bytes(raw)
            return replace(export, size=len(raw), sha256=hashlib.sha256(raw).hexdigest())

    result = judge(catalogue, tmp_path, Ambiguous(7))
    assert result.verdict is Verdict.INCONCLUSIVE and "duplicate JSON key" in result.rationale


def test_invalid_utf8_inside_a_json_string(catalogue, tmp_path):
    class Inner(History):
        def export_audit_log(self):
            export = super().export_audit_log()
            raw = self.path.read_bytes().replace(b'"NEW"', b'"NEW", "note": "\xff"', 1)
            assert b'"\xff"' in raw
            self.path.write_bytes(raw)
            return replace(export, size=len(raw), sha256=hashlib.sha256(raw).hexdigest())

    result = judge(catalogue, tmp_path, Inner(7))
    assert result.verdict is Verdict.INCONCLUSIVE and not result.coverage.measured


def test_nesting_beyond_any_limit_is_unreadable(catalogue, tmp_path):
    class Deep(History):
        def export_audit_log(self):
            raw = text(BEYOND_ANY_LIMIT).encode()
            self.path.write_bytes(raw)
            return ExportedLog(
                path=self.path,
                size=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                declared_format={"format": "se-018-history-v1"},
            )

    result = judge(catalogue, tmp_path, Deep(7))
    assert result.verdict is Verdict.INCONCLUSIVE and not result.coverage.measured


def test_rationale_names_the_outcome(catalogue, tmp_path):
    assert judge(catalogue, tmp_path / "ok", History(7)).rationale == (
        "The measured history matches the four observations."
    )
    failed = judge(catalogue, tmp_path / "bad", History(7, fault="priority"))
    assert failed.rationale == "History failed: priority"


def test_export_failure_keeps_the_log_export_instrument(catalogue, tmp_path):
    class Broken(History):
        def export_audit_log(self):
            export = super().export_audit_log()
            self.path.write_bytes(b"{")
            return replace(export, size=1, sha256=hashlib.sha256(b"{").hexdigest())

    result = judge(catalogue, tmp_path, Broken(7))
    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.instruments == ("log_export", "cycle-comparison")
