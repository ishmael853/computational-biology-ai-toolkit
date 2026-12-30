"""Run pip-audit and enforce narrowly scoped temporary exceptions."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from typing import Any, TypedDict


class ExceptionPolicy(TypedDict):
    package: str
    version: str
    vulnerability: str
    review_by: date


EXCEPTION: ExceptionPolicy = {
    "package": "pillow",
    "version": "13.0.0",
    "vulnerability": "CVE-2026-137940",
    "review_by": date(2027, 1, 31),
}


def validate_report(report: dict[str, Any], today: date | None = None) -> list[str]:
    """Return errors for vulnerabilities outside the documented exception."""
    today = today or date.today()
    errors: list[str] = []
    accepted = 0
    pillow_entries = 0

    dependencies = report.get("dependencies")
    if not isinstance(dependencies, list):
        return ["Invalid pip-audit report: dependencies must be a list."]

    for dependency in dependencies:
        if not isinstance(dependency, dict):
            errors.append("Invalid dependency entry.")
            continue

        name = dependency.get("name")
        version = dependency.get("version")

        if not isinstance(name, str):
            errors.append("Invalid dependency name.")
            continue

        if dependency.get("skip_reason") is not None:
            if name.lower() != "computational-biology-ai-toolkit":
                errors.append(f"Unexpected skipped dependency: {name}.")
            elif dependency.get("vulns"):
                errors.append(
                    f"Skipped dependency {name} unexpectedly contains vulnerabilities."
                )

            continue

        if not isinstance(version, str):
            errors.append(f"Invalid dependency version for {name}.")
            continue

        if name.lower() == EXCEPTION["package"]:
            pillow_entries += 1

        vulnerabilities = dependency.get("vulns", [])
        if not isinstance(vulnerabilities, list):
            errors.append(f"Invalid vulnerability list for {name}.")
            continue

        for vulnerability in vulnerabilities:
            if not isinstance(vulnerability, dict):
                errors.append("Invalid vulnerability entry.")
                continue

            fix_versions = vulnerability.get("fix_versions")
            expected = (
                name.lower() == EXCEPTION["package"]
                and version == EXCEPTION["version"]
                and vulnerability.get("id") == EXCEPTION["vulnerability"]
                and isinstance(fix_versions, list)
                and not fix_versions
            )

            if expected:
                accepted += 1
                if today > EXCEPTION["review_by"]:
                    errors.append(
                        "Temporary Pillow exception has expired for CVE-2026-137940; "
                        "review or remove the exception."
                    )
                continue

            errors.append(
                f"Unaccepted vulnerability: {name} {version} {vulnerability.get('id')}"
            )

    if pillow_entries != 1:
        errors.append(
            "Expected exactly one Pillow entry in the audit inventory; "
            f"found {pillow_entries}."
        )

    if accepted > 1:
        errors.append("Temporary Pillow exception matched more than once.")

    if accepted == 1 and today <= EXCEPTION["review_by"]:
        print(
            "WARNING: Accepted unresolved vulnerability: "
            "Pillow 13.0.0 / CVE-2026-137940. "
            f"Review by {EXCEPTION['review_by']}."
        )

    return errors


def main() -> int:
    """Run pip-audit and enforce the exception policy."""
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip_audit",
                "--format",
                "json",
                "--skip-editable",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        print(f"Unable to execute pip-audit: {exc}", file=sys.stderr)
        return 2

    if result.returncode not in (0, 1):
        print(
            f"pip-audit failed with exit code {result.returncode}.",
            file=sys.stderr,
        )
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        return 2

    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        print(f"Invalid pip-audit JSON output: {exc}", file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        return 2

    if not isinstance(report, dict):
        print("Invalid pip-audit report: expected a JSON object.", file=sys.stderr)
        return 2

    errors = validate_report(report)

    dependencies = report.get("dependencies")
    has_vulnerabilities = isinstance(dependencies, list) and any(
        isinstance(dependency, dict) and bool(dependency.get("vulns"))
        for dependency in dependencies
    )

    if (result.returncode == 1) != has_vulnerabilities:
        errors.append("pip-audit exit status does not match its reported findings.")

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        return 1

    print("Dependency audit policy passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
