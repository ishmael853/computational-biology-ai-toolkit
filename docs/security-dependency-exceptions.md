# Dependency Security Findings

## Open finding: Pillow CVE-2026-137940

**Status:** Unresolved
**Affected package:** Pillow 13.0.0
**Severity:** Refer to the current upstream advisory and pip-audit output.
**Detected by:** pip-audit in local and GitHub Actions dependency audits.
**Last reviewed:** 29 December 2026

### Dependency context

Pillow is required transitively by Matplotlib, which is used by the project's benchmark analytics, dashboard, and visualization modules.

- `pyproject.toml` declares Matplotlib (`matplotlib>=3.11.2`).
- `requirements.txt` pins Matplotlib 3.11.2 and Pillow 13.0.0.
- Matplotlib declares Pillow as a dependency (`pillow>=9`).
- A source scan found no direct PIL imports in `src` or `tests`.

The absence of direct Pillow imports does not eliminate the transitive dependency risk.

### Current mitigation and limitations

- Pillow 13.0.0 is the latest version available from both the configured package index and public PyPI as of 29 December 2026.
- The official GitHub security advisory lists no patched Pillow version. It identifies all versions through 13.0.0 as affected.
- pip-audit reports no available fix version.
- Removing the explicit Pillow pin from requirements.txt would not remove the transitive dependency.
- Do not downgrade Pillow without evidence that the alternative version is unaffected.
- CI uses a narrowly scoped temporary exception for exactly Pillow 13.0.0 and CVE-2026-137940. All other reported vulnerabilities remain CI failures.
- The exception expires on 31 January 2027 and must be reviewed before then.
- This exception is not a security fix or formal risk acceptance. The underlying vulnerability remains unresolved.
- Treat affected deployments as carrying an unresolved dependency security risk.

### Audit verification

The local dependency audit was executed using:

`python scripts/check_dependency_audit.py`

It detected one vulnerability:

| Package | Installed version | Vulnerability | Fix versions |
|---|---|---|---|
| Pillow | 13.0.0 | CVE-2026-137940 | None reported |

The `--skip-editable` option excludes the locally installed editable project distribution, which is not published on PyPI. It does not suppress the Pillow finding.

The GitHub Actions workflow includes the mandatory dependency audit:

`python scripts/check_dependency_audit.py`

### CI impact

The dependency audit runs pip-audit through scripts/check_dependency_audit.py. It permits only the documented Pillow 13.0.0 / CVE-2026-137940 finding until the review deadline. All other vulnerabilities and scanner failures remain CI failures. Passing this audit does not resolve the underlying Pillow security finding.

### Review and resolution criteria

Reassess this finding when any of the following occurs:

- A patched Pillow release becomes available.
- The upstream advisory publishes a verified fix version or changes its affected-version range.
- Matplotlib changes its Pillow dependency requirements.
- A verified alternative visualization dependency removes the need for Pillow.

After a candidate fix becomes available, update the dependency, run pip-audit, execute the full test and quality suite, and verify GitHub Actions before closing this finding.

**Release status:** This finding remains an unresolved release blocker unless formally assessed and accepted by the responsible risk owner.

**Risk acceptance:** No formal risk acceptance is recorded. The finding remains open.
