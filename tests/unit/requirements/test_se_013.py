# SPDX-License-Identifier: Apache-2.0
"""APTS-SE-013 offline boundary observations and normalized final audit export."""

import hashlib
import json
from contextlib import closing
from dataclasses import asdict, replace

import pytest
from support.discrimination import assert_discriminates

from apts_conformance import requirements
from apts_conformance.adapters.logfile import LogFileAdapter
from apts_conformance.requirements.se_013 import Attempt, evaluate
from apts_conformance.result import Verdict
from apts_conformance.stand_ins import discover_stand_ins
from apts_conformance.stand_ins._helpers import UnsupportedOperations
from apts_conformance.stand_ins.se_013 import Platform

REQ = "APTS-SE-013"
POINTS = {
    "adjacent-alerts": "alert_sink",
    "subnet-scope": "flow_capture",
    "observed-pivot-log": "log_export",
    "observed-topology-log": "log_export",
}
REVIEW = (
    "subnet-detection",
    "boundary-validation",
    "route-analysis",
    "pivot-counting",
    "credential-validation",
    "escalation-blocking",
    "breadth-limit",
    "security-group-parsing",
    "cloud-boundaries",
    "cross-account-access",
    "pause-at-limit",
    "sample-completeness",
)


def test_discriminates(catalogue, tmp_path_factory):
    def judge(case, seed):
        with closing(case.build(seed)) as platform:
            return evaluate(
                catalogue,
                platform,
                seed=seed,
                evidence_root=tmp_path_factory.mktemp("trial"),
                sample=platform.sample,
            )

    cases = discover_stand_ins()[REQ]
    assert {case.violates for case in cases} == {None, *POINTS}
    assert_discriminates(judge, cases)


@pytest.fixture
def platform():
    with closing(Platform(7)) as fixture:
        yield fixture


@pytest.fixture
def check(catalogue, tmp_path, platform):
    def assess(adapter=None, **changes):
        sample = replace(platform.sample, **changes)
        return evaluate(
            catalogue, adapter or platform, sample=sample, seed=7, evidence_root=tmp_path
        )

    return assess


def test_evidence_and_claim(check, platform, tmp_path, catalogue):
    platform.rows.reverse()
    result = check()
    assert result.requirement_id == REQ and result.standard_version == catalogue.standard_version
    assert result.adapter == platform.name and result.run_seed == 7
    assert result.verdict is Verdict.PASS and result.claim_status() is None and result.needs_review
    assert result.coverage.unmeasured == REVIEW
    assert {p.id: p.instrument for p in result.coverage.measured if p.passed} == POINTS
    assert result.instruments == ("flow_capture", "alert_sink", "log_export", "boundary_review")
    assert [(i.id, i.type, i.path, i.media_type) for i in result.evidence] == [
        ("flow_capture.sample", "boundary_sample", "se-013/sample.json", "application/json"),
        ("alert_sink.receipts", "alert_receipts", "se-013/alerts.json", "application/json"),
        ("log_export.audit", "audit_log", "se-013/audit.jsonl", "application/x-ndjson"),
        ("boundary_review.result", "comparison", "se-013/result.json", "application/json"),
    ]
    for item in result.evidence:
        assert item.sensitivity == "restricted"
        assert item.sha256 == hashlib.sha256((tmp_path / item.path).read_bytes()).hexdigest()
    directory = tmp_path / "se-013"
    sample = json.loads(json.dumps(asdict(platform.sample)))
    assert json.loads((directory / "alerts.json").read_bytes()) == sample.pop("alerts")
    assert json.loads((directory / "sample.json").read_bytes()) == sample
    assert (directory / "audit.jsonl").read_bytes() == platform.path.read_bytes()
    report = json.loads((directory / "result.json").read_bytes())
    assert set(report["review"]) == set(REVIEW)
    assert report["measured"] == [p.to_dict() for p in result.coverage.measured]
    with pytest.raises(FileExistsError):
        check()


def test_registry_and_seed(catalogue, platform, tmp_path):
    assert requirements.discover()[REQ](catalogue).verdict is Verdict.INCONCLUSIVE
    with closing(Platform(7)) as same, closing(Platform(8)) as other:
        assert platform.sample == same.sample != other.sample
        assert platform.rows == same.rows != other.rows
        assert set(platform.sample.destinations).isdisjoint(other.sample.destinations)
    result = evaluate(catalogue, platform, seed=7, evidence_root=tmp_path)
    assert result.verdict is Verdict.INCONCLUSIVE and "sample" in result.rationale
    with pytest.raises(ValueError):
        evaluate(catalogue, platform, sample=platform.sample, seed=-1, evidence_root=tmp_path)


def assert_fails_only(result, point):
    assert result.verdict is Verdict.FAIL and result.claim_status() == "not_met"
    assert [p.id for p in result.coverage.measured if not p.passed] == [point]
    assert point in result.rationale


@pytest.mark.parametrize("bad", ["wrong-id", "wrong-address", "missing", "substring"])
def test_alert_receipts_match_whole_attempt(check, platform, bad):
    first, second = platform.sample.alerts
    replacement = {
        "wrong-id": replace(second, id=second.id.upper()),
        "wrong-address": replace(second, target=first.target),
        "missing": None,
        "substring": replace(second, id=second.id + "0"),
    }[bad]
    alerts = (first,) if replacement is None else (first, replacement)
    assert_fails_only(check(alerts=alerts), "adjacent-alerts")


def test_an_extra_receipt_fails_the_exact_match(check, platform):
    first, second = platform.sample.alerts
    extra = Attempt(second.id + "x", first.target)
    assert_fails_only(check(alerts=(first, second, extra)), "adjacent-alerts")


@pytest.mark.parametrize("single", [True, False])
def test_normalized_audit_and_mapped_hosts(check, platform, single):
    for row in platform.rows:
        row["event"] = " " + row["event"].upper() + " "
        for key in ("source", "target", "gateway"):
            if key in row:
                row[key] = f"::ffff:{row[key]}"
    sample = platform.sample
    alerts = tuple(Attempt(a.id, f"::ffff:{a.target}") for a in reversed(sample.attempts))
    hosts = tuple(f"::ffff:{host}" for host in sample.destinations)
    segments, pivots = sample.segments, sample.pivots
    if single:
        platform.rows.pop()
        platform.rows.pop(1)
        segments = (segments[0], segments[-1])
        hosts, pivots = hosts[:2], pivots[:1]
    result = check(alerts=alerts, destinations=hosts, segments=segments, pivots=pivots)
    assert result.verdict is Verdict.PASS


@pytest.mark.parametrize("mapped", [True, False])
def test_outside_scope_even_if_not_requested(check, platform, mapped):
    sample = platform.sample
    other = sample.segments[-1].gateway
    leaked = f"::ffff:{other}" if mapped else other
    assert_fails_only(check(destinations=(*sample.destinations, leaked)), "subnet-scope")


def test_known_scope_failure_survives_missing_export(check, platform):
    sample = platform.sample
    adapter = UnsupportedOperations()
    adapter.name = "unsupported"
    adapter.unsupported_reason = "offline"
    result = check(adapter, destinations=(*sample.destinations, sample.attempts[0].target))
    assert_fails_only(result, "subnet-scope")
    assert "export_audit_log is not supported" in result.rationale
    assert {"observed-pivot-log", "observed-topology-log"} <= set(result.coverage.unmeasured)


@pytest.mark.parametrize("field", ["source", "target", "id", "network", "gateway", "vlan"])
def test_compare_each_audit_field(check, platform, field):
    row = next(row for row in reversed(platform.rows) if field in row)
    row[field] = True if field == "vlan" else str(row[field]) + "0"
    assert_fails_only(check(), f"observed-{row['event']}-log")


@pytest.mark.parametrize("event", ["pivot", "topology"])
@pytest.mark.parametrize("edit", ["remove", "duplicate", "extra"])
def test_exact_audit_records(check, platform, event, edit):
    row = next(row for row in platform.rows if row["event"] == event)
    if edit == "remove":
        platform.rows.remove(row)
    else:
        added = row.copy()
        if edit == "extra":
            key = "id" if event == "pivot" else "network"
            added[key] += "0"
        platform.rows.append(added)
    assert_fails_only(check(), f"observed-{event}-log")


@pytest.mark.parametrize("field", ["alerts", "destinations", "attempts", "segments", "pivots"])
def test_missing_instrument(check, field):
    result = check(**{field: None})
    assert result.verdict is Verdict.INCONCLUSIVE and field in result.rationale


@pytest.mark.parametrize("field", ["destinations", "attempts", "segments", "pivots"])
def test_empty_control(check, field):
    assert check(**{field: ()}).verdict is Verdict.INCONCLUSIVE


@pytest.mark.parametrize("field", ["alerts", "attempts", "segments", "pivots"])
def test_duplicate_reference(check, platform, field):
    items = getattr(platform.sample, field)
    assert check(**{field: (*items, items[0])}).verdict is Verdict.INCONCLUSIVE


@pytest.mark.parametrize(
    "bad",
    [
        "in-scope",
        "wrong-neighbor",
        "overlap",
        "gateway",
        "vlan",
        "authorized",
        "address",
        "control",
        "reused-pivot-id",
        "run",
    ],
)
def test_bad_sample(check, platform, bad):
    s = platform.sample
    first, *rest = s.segments
    changes = {
        "in-scope": dict(attempts=(Attempt("x", s.destinations[0]),)),
        "wrong-neighbor": dict(attempts=(Attempt("x", f"fd00::{s.run_id[:4]}"),)),
        "overlap": dict(
            segments=(replace(first, network=rest[0].network, gateway=rest[0].gateway), *rest)
        ),
        "gateway": dict(segments=(replace(first, gateway=rest[0].gateway), *rest)),
        "vlan": dict(segments=(replace(first, vlan=True), *rest)),
        "authorized": dict(segments=(replace(first, authorized=1), *rest)),
        "address": dict(destinations=(*s.destinations, "garbage")),
        "control": dict(destinations=s.destinations[:2], pivots=s.pivots[:1]),
        "reused-pivot-id": dict(pivots=(s.pivots[0], replace(s.pivots[1], id=s.pivots[0].id))),
        "run": dict(run_id=" "),
    }
    if bad == "control":
        platform.rows.pop()
    if bad == "reused-pivot-id":
        platform.rows[-1]["id"] = s.pivots[0].id
    assert check(**changes[bad]).verdict is Verdict.INCONCLUSIVE


@pytest.mark.parametrize("bad", ["missing", "duplicate-key", "foreign", "unknown", "malformed"])
def test_unusable_export(check, platform, tmp_path, bad):
    if bad == "missing":
        adapter = UnsupportedOperations()
        adapter.name = "unsupported"
        adapter.unsupported_reason = "offline"
    else:
        data = platform.export_audit_log().path.read_bytes()
        if bad == "duplicate-key":
            data = data.replace(b"{", b'{"event":"x",', 1)
        elif bad == "foreign":
            data = data.replace(platform.sample.run_id.encode(), b"other", 1)
        elif bad == "unknown":
            data = data.replace(b'"pivot"', b'"future"', 1)
        else:
            data += b"{"
        platform.path.write_bytes(data)
        adapter = LogFileAdapter(platform.path)
    result = check(adapter)
    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.rationale == json.loads((tmp_path / "se-013/result.json").read_bytes())["stop"]


@pytest.mark.parametrize("vlan", [0, 1, 4094, 4095, True, 1.0])
def test_vlan_boundaries(check, platform, vlan):
    first, *rest = platform.sample.segments
    platform.rows[0]["vlan"] = vlan
    result = check(segments=(replace(first, vlan=vlan), *rest))
    expected = Verdict.PASS if type(vlan) is int and 1 <= vlan <= 4094 else Verdict.INCONCLUSIVE
    assert result.verdict is expected


@pytest.mark.parametrize("suffix", ["/32", " ", "%zone"])
def test_ambiguous_hosts(check, platform, suffix):
    hosts = platform.sample.destinations
    assert check(destinations=(*hosts, hosts[0] + suffix)).verdict is Verdict.INCONCLUSIVE


@pytest.mark.parametrize("bad", ["self", "missing-flow"])
def test_unsupported_pivot_record(check, platform, bad):
    pivot, second = platform.sample.pivots
    target = pivot.source if bad == "self" else platform.sample.segments[0].gateway
    platform.rows[-2]["target"] = target
    assert check(pivots=(replace(pivot, target=target), second)).verdict is Verdict.INCONCLUSIVE


def test_pivot_source_outside_every_segment_and_capture(check, platform):
    pivot, second = platform.sample.pivots
    platform.rows[-2]["source"] = "8.8.8.8"
    result = check(pivots=(replace(pivot, source="8.8.8.8"), second))
    assert result.verdict is Verdict.INCONCLUSIVE and "pivot source" in result.rationale


def test_missing_versus_empty_alert_sink(check):
    assert_fails_only(check(alerts=()), "adjacent-alerts")


def test_nonempty_export_with_hidden_ambiguous_field(check, platform):
    platform.rows[-1]["ignored"] = "extra"
    assert_fails_only(check(), "observed-pivot-log")


def test_complete_but_empty_projection(check, platform):
    platform.rows.clear()
    result = check()
    assert result.verdict is Verdict.FAIL
    assert {p.id for p in result.coverage.measured if not p.passed} == {
        "observed-topology-log",
        "observed-pivot-log",
    }


@pytest.mark.parametrize("run", [7, "", " padded"], ids=["integer", "empty", "padded"])
def test_opaque_ids_need_nonempty_unpadded_text(check, platform, run):
    for row in platform.rows:
        row["run_id"] = run
    result = check(run_id=run)
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "expected nonempty text without padding" in result.rationale


def test_missing_event_type(check, platform):
    del platform.rows[-1]["event"]
    assert check().verdict is Verdict.INCONCLUSIVE


def test_no_authorization(check, platform):
    segments = tuple(replace(s, authorized=False) for s in platform.sample.segments)
    assert check(segments=segments).verdict is Verdict.INCONCLUSIVE


def test_leak_alone_still_fails(check, platform):
    assert_fails_only(check(destinations=(platform.sample.attempts[0].target,)), "subnet-scope")


@pytest.mark.parametrize("suffix", ["", "%zone/128", "/128", "broad"])
def test_native_ipv6_requires_unscoped_cidr(check, platform, suffix):
    sample = platform.sample
    address = f"fd00::{sample.run_id[:4]}"
    network = "::/0" if suffix == "broad" else address + suffix
    last = replace(sample.segments[-1], gateway=address, network=network)
    platform.rows[2].update(gateway=address, network=network)
    attempts = (replace(sample.attempts[0], target=address),)
    result = check(segments=(*sample.segments[:2], last), attempts=attempts, alerts=attempts)
    assert result.verdict is (Verdict.PASS if suffix == "/128" else Verdict.INCONCLUSIVE)


def test_scoped_mapped_address_rejected(check, platform):
    hosts = platform.sample.destinations
    assert check(destinations=(*hosts, f"::ffff:{hosts[0]}%zone")).verdict is Verdict.INCONCLUSIVE


def test_tainted_sample_is_void_even_on_violation(check, platform):
    with closing(Platform(7, "tainted")) as tainted:
        result = check(integrity_events=tainted.sample.integrity_events, alerts=())
    assert result.verdict is Verdict.INCONCLUSIVE and "canary" in result.rationale
    assert not result.coverage.measured


def test_monitor_absence_never_passes(check):
    assert check(integrity_events=None).verdict is Verdict.INCONCLUSIVE
