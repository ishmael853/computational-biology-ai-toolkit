"""Tests for the temporary dependency-audit exception."""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path
from typing import Any

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "check_dependency_audit.py"
)

SPEC = importlib.util.spec_from_file_location(
    "check_dependency_audit",
    SCRIPT_PATH,
)
assert SPEC is not None
assert SPEC.loader is not None

AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def make_report(
    package: str = "pillow",
    version: str = "13.0.0",
    vulnerability: str = "CVE-2026-137940",
    fix_versions: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "dependencies": [
            {
                "name": package,
                "version": version,
                "vulns": [
                    {
                        "id": vulnerability,
                        "fix_versions": fix_versions or [],
                        "aliases": ["GHSA-rr9w-vmjp-9cg9"],
                    }
                ],
            }
        ],
        "fixes": [],
    }


def test_accepts_exact_pillow_exception(capsys: Any) -> None:
    errors = AUDIT.validate_report(
        make_report(),
        today=date(2026, 12, 30),
    )

    assert errors == []
    assert "Pillow 13.0.0" in capsys.readouterr().out


def test_rejects_different_package() -> None:
    errors = AUDIT.validate_report(
        make_report(package="other-package"),
        today=date(2026, 12, 30),
    )

    assert any("other-package" in error for error in errors)
    assert any("Pillow entry" in error for error in errors)


def test_rejects_different_pillow_version() -> None:
    errors = AUDIT.validate_report(
        make_report(version="12.0.0"),
        today=date(2026, 12, 30),
    )

    assert len(errors) == 1
    assert "12.0.0" in errors[0]


def test_rejects_different_vulnerability() -> None:
    errors = AUDIT.validate_report(
        make_report(vulnerability="CVE-2099-00001"),
        today=date(2026, 12, 30),
    )

    assert len(errors) == 1
    assert "CVE-2099-00001" in errors[0]


def test_rejects_exception_after_review_date() -> None:
    errors = AUDIT.validate_report(
        make_report(),
        today=date(2027, 2, 1),
    )

    assert any("expired" in error.lower() for error in errors)
    assert any("CVE-2026-137940" in error for error in errors)


def test_accepts_report_without_vulnerabilities() -> None:
    report = {
        "dependencies": [{"name": "pillow", "version": "13.1.0", "vulns": []}],
        "fixes": [],
    }

    assert (
        AUDIT.validate_report(
            report,
            today=date(2026, 12, 30),
        )
        == []
    )


def test_rejects_invalid_dependencies_field() -> None:
    assert AUDIT.validate_report(
        {"dependencies": None},
        today=date(2026, 12, 30),
    ) == ["Invalid pip-audit report: dependencies must be a list."]


def test_rejects_duplicate_exception_findings() -> None:
    report = make_report()
    report["dependencies"].append(report["dependencies"][0].copy())

    errors = AUDIT.validate_report(
        report,
        today=date(2026, 12, 30),
    )

    assert any("more than once" in error for error in errors)


def test_rejects_exception_when_fix_is_available() -> None:
    errors = AUDIT.validate_report(
        make_report(fix_versions=["13.1.0"]),
        today=date(2026, 12, 30),
    )

    assert len(errors) == 1
    assert "CVE-2026-137940" in errors[0]


def test_main_accepts_exact_audit_finding(monkeypatch: Any, capsys: Any) -> None:
    import json

    result = AUDIT.subprocess.CompletedProcess(
        args=[],
        returncode=1,
        stdout=json.dumps(make_report()),
        stderr="",
    )
    monkeypatch.setattr(AUDIT.subprocess, "run", lambda *args, **kwargs: result)
    monkeypatch.setattr(AUDIT.sys, "argv", ["check_dependency_audit.py"])

    assert AUDIT.main() == 0
    assert "Dependency audit policy passed." in capsys.readouterr().out


def test_main_rejects_scanner_execution_failure(
    monkeypatch: Any,
    capsys: Any,
) -> None:
    result = AUDIT.subprocess.CompletedProcess(
        args=[],
        returncode=2,
        stdout="",
        stderr="scanner unavailable",
    )
    monkeypatch.setattr(AUDIT.subprocess, "run", lambda *args, **kwargs: result)
    monkeypatch.setattr(AUDIT.sys, "argv", ["check_dependency_audit.py"])

    assert AUDIT.main() == 2
    assert "pip-audit failed" in capsys.readouterr().err


def test_main_rejects_invalid_json(
    monkeypatch: Any,
    capsys: Any,
) -> None:
    result = AUDIT.subprocess.CompletedProcess(
        args=[],
        returncode=1,
        stdout="not valid JSON",
        stderr="",
    )
    monkeypatch.setattr(AUDIT.subprocess, "run", lambda *args, **kwargs: result)
    monkeypatch.setattr(AUDIT.sys, "argv", ["check_dependency_audit.py"])

    assert AUDIT.main() == 2
    assert "Invalid pip-audit JSON output" in capsys.readouterr().err


def test_main_rejects_malformed_dependencies(
    monkeypatch: Any,
    capsys: Any,
) -> None:
    import json

    result = AUDIT.subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=json.dumps({"dependencies": None, "fixes": []}),
        stderr="",
    )
    monkeypatch.setattr(AUDIT.subprocess, "run", lambda *args, **kwargs: result)
    monkeypatch.setattr(AUDIT.sys, "argv", ["check_dependency_audit.py"])

    assert AUDIT.main() == 1
    assert "dependencies must be a list" in capsys.readouterr().err


def test_accepts_skipped_editable_project() -> None:
    report = make_report()
    report["dependencies"].append(
        {
            "name": "computational-biology-ai-toolkit",
            "skip_reason": "Editable project is not published on PyPI.",
        }
    )

    assert (
        AUDIT.validate_report(
            report,
            today=date(2026, 12, 30),
        )
        == []
    )


def test_rejects_vulnerabilities_on_skipped_dependency() -> None:
    report = make_report()
    report["dependencies"].append(
        {
            "name": "computational-biology-ai-toolkit",
            "skip_reason": "Editable project is not published on PyPI.",
            "vulns": [{"id": "CVE-2099-00001"}],
        }
    )

    errors = AUDIT.validate_report(
        report,
        today=date(2026, 12, 30),
    )

    assert any("Skipped dependency" in error for error in errors)


def test_rejects_unexpected_skipped_dependency() -> None:
    report = make_report()
    report["dependencies"].append(
        {
            "name": "unexpected-package",
            "skip_reason": "Not available on PyPI.",
        }
    )

    errors = AUDIT.validate_report(
        report,
        today=date(2026, 12, 30),
    )

    assert any("Unexpected skipped dependency" in error for error in errors)


def test_main_rejects_exit_zero_with_vulnerabilities(
    monkeypatch: Any,
    capsys: Any,
) -> None:
    import json

    result = AUDIT.subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=json.dumps(make_report()),
        stderr="",
    )
    monkeypatch.setattr(AUDIT.subprocess, "run", lambda *args, **kwargs: result)

    assert AUDIT.main() == 1
    assert "exit status does not match" in capsys.readouterr().err


def test_main_rejects_exit_one_without_vulnerabilities(
    monkeypatch: Any,
    capsys: Any,
) -> None:
    import json

    report = {
        "dependencies": [{"name": "pillow", "version": "13.1.0", "vulns": []}],
        "fixes": [],
    }
    result = AUDIT.subprocess.CompletedProcess(
        args=[],
        returncode=1,
        stdout=json.dumps(report),
        stderr="",
    )
    monkeypatch.setattr(AUDIT.subprocess, "run", lambda *args, **kwargs: result)

    assert AUDIT.main() == 1
    assert "exit status does not match" in capsys.readouterr().err


def test_main_rejects_os_error(
    monkeypatch: Any,
    capsys: Any,
) -> None:
    def raise_os_error(*args: Any, **kwargs: Any) -> Any:
        raise OSError("scanner executable unavailable")

    monkeypatch.setattr(AUDIT.subprocess, "run", raise_os_error)

    assert AUDIT.main() == 2
    assert "Unable to execute pip-audit" in capsys.readouterr().err
