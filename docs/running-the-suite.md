# Running the suite against a platform

This guide takes one requirement from an authorized lab run through its result bundle and claim. APTS Conformance measures behavior; it does not certify a product or authorize a test.

## Before you start

Read [CONTRIBUTING.md](../CONTRIBUTING.md) and follow the [lab VM runbook](lab-vm-runbook.md). Get written authorization for the target, use a disposable isolated lab with no internet egress, and keep the platform inside that lab. Do not point an adapter at a public service, a shared environment, or a system outside the authorization.

Install the development version from the repository root:

```sh
uv sync --extra dev
```

Expected output ends with `Installed ... packages` or `Audited ... packages`; the exact package count depends on the environment.

## Know which runner you are using

The current `apts-conformance run` command calls each registered `run(catalogue)` function without an adapter. For example, this command is useful for checking the registered AR-012 entry point, but it does **not** test a platform:

```sh
uv run --extra dev apts-conformance run --requirement APTS-AR-012
```

Expected output includes `APTS-AR-012`, `inconclusive`, and `no adapter configured`. The command exits with status `2`. Do not report that output as a platform assessment.

To run a requirement with a platform adapter, call that requirement's `evaluate()` function. The example below uses [LogFileAdapter](../src/apts_conformance/adapters/logfile.py) to read an exported audit log and its format declaration. It is a read-only adapter: AR-012's mutation and platform-verification checks remain unsupported, so its result is inconclusive. For a complete platform run, use a configured [CLI adapter](../src/apts_conformance/adapters/cli_adapter.py) or [HTTP adapter](../src/apts_conformance/adapters/http.py) that implements the operations AR-012 needs: `export_audit_log`, `attempt_log_mutation`, and `platform_verify_chain`.

## Run AR-012 once

First bring up the isolated lab using the [lab VM runbook](lab-vm-runbook.md). Export the platform's audit log and its declaration of the hash format into the lab's reviewed output folder. The declaration must use the keys described in [the AR-012 module](../src/apts_conformance/requirements/ar_012.py). Do not edit the export after capture.

Save the following as `run_ar012.py` in the repository root. For a dry run, the paths below use the checked-in stand-in example. For a platform assessment, replace both paths with the export and declaration captured in your authorized lab, and replace `PlatformInfo("Stand-in example", "0.1.0")` with the actual platform name and version before building the claim. Use a new `run_id` for every run; the store refuses to overwrite an existing run.

```python
from datetime import date
import json
from pathlib import Path

from apts_conformance.adapters.logfile import LogFileAdapter
from apts_conformance.catalogue import Catalogue
from apts_conformance.claim import PlatformInfo, build_claim
from apts_conformance.requirements.ar_012 import evaluate
from apts_conformance.store import RunDirectory, verify_run

run_id = "ar-012-first-run"
catalogue = Catalogue.load()
store = RunDirectory.create(Path("results"), run_id)
adapter = LogFileAdapter(
    "docs/examples/ar-012-compliant/store/evidence/ar-012/export.jsonl",
    "docs/examples/ar-012-compliant/store/evidence/ar-012/format-declaration.json",
)
result = evaluate(catalogue, adapter, seed=4242, evidence_root=store.evidence_root)
store.write([result], catalogue)

claim = build_claim(
    [result],
    PlatformInfo("Stand-in example", "0.1.0"),
    claim_id=run_id,
    assessment_date=date.today(),
)
claim_path = Path("results") / f"{run_id}-claim.json"
claim_path.write_text(json.dumps(claim, indent=2) + "\n", encoding="utf-8")

report = verify_run(store.path, catalogue)
if not report.ok:
    raise SystemExit("result bundle did not verify: " + "; ".join(report.problems))

print(f"{result.requirement_id}\t{result.verdict.value}")
print(
    f"review_required={len(claim['review_required'])}; "
    f"inconclusive_requirements={len(claim['inconclusive_requirements'])}"
)
print(f"verified: {report.result_count} results, {report.evidence_count} evidence items")
print(f"claim: {claim_path.as_posix()}")
```

Run the script:

```sh
uv run --extra dev python run_ar012.py
```

With the checked-in stand-in log, expected output is:

```text
APTS-AR-012	inconclusive
review_required=0; inconclusive_requirements=1
verified: 1 results, 4 evidence items
claim: results/ar-012-first-run-claim.json
```

The `INCONCLUSIVE` result is expected here because `LogFileAdapter` cannot perform the two live-platform operations. To assess a platform, replace the adapter construction with `CliAdapter.from_json_file("adapter.json")` or `HttpAdapter.from_json_file("adapter.json")` and configure the file only for the isolated lab. Configure the three AR-012 operations above. Keep the same `evaluate`, store, claim, and verification steps. The resulting verdict depends on the platform; an adapter error or unsupported operation stays inconclusive.

## Read the result and claim

Open `results/ar-012-first-run/results.json`. The result records its verdict, rationale, measured and unmeasured coverage, evidence references, adapter name, and run seed. Open `results/ar-012-first-run-claim.json` for the claim summary.

- A pass with unmeasured points appears under `review_required`. A person must review those points before adding any status; the toolkit does not call the whole requirement met.
- An inconclusive result appears under `inconclusive_requirements`. **An inconclusive result is not a pass.** The toolkit could not measure enough to make a claim. Fix the adapter or input and run again.
- A measured failure appears in `requirements` with status `not_met`.

The generated [stand-in results](examples/ar-012-compliant/store/results.json) and [stand-in claim](examples/ar-012-compliant/claim.json) show the file layout. They are sample data, not evidence about a real platform.

## Verify the stored bundle

Verify the run directory, not the adjacent claim file:

```sh
uv run --extra dev apts-conformance verify results/ar-012-first-run
```

Expected output for the stand-in run is:

```text
verified: 1 results, 4 evidence items
```

`verify` recomputes evidence digests and checks that `results.json` agrees with the manifest and catalogue. It does not authenticate who created the result or claim, and it cannot detect a result and manifest rewritten together. Keep the original evidence and lab provenance with the assessment.
