# Dependency Security Findings

## Open finding: Pillow CVE-2026-137940

**Status:** Unresolved
**Affected package:** Pillow 13.0.0
**Severity:** Refer to the current upstream advisory and pip-audit output.
**Detected by:** pip-audit in local and GitHub Actions dependency audits.
**Recorded:** 23 December 2026

### Dependency context

Pillow is installed as a dependency of the scientific visualization stack. Matplotlib requires Pillow. The project currently pins Pillow 13.0.0 in requirements.txt.

A source scan found no direct PIL imports in the application source or tests. This reduces direct application-level use but does not eliminate the vulnerability or its transitive dependency risk.

### Current mitigation and limitations

- Pillow 13.0.0 is the latest version available from the configured package index at the time of this assessment.
- No verified patched release or fix version is currently available from the checked package sources.
- Do not downgrade Pillow without evidence that the alternative version is unaffected.
- Do not suppress this finding or weaken the mandatory CI dependency audit.
- Treat affected deployments as carrying an unresolved dependency security risk.

### CI impact

The PostgreSQL integration tests, automated tests, formatting, linting, type checks, benchmark integrity checks, and distribution checks passed in GitHub Actions.

The workflow remains unsuccessful because the mandatory pip-audit step detects CVE-2026-137940 in Pillow 13.0.0.

### Review and resolution criteria

Reassess this finding when any of the following occurs:

- A patched Pillow release becomes available.
- The upstream advisory publishes a verified fix version or changes its affected-version range.
- Matplotlib changes its Pillow dependency requirements.

After a candidate fix becomes available, update the dependency, run pip-audit, execute the full test and quality suite, and verify GitHub Actions before closing this finding.

**Risk acceptance:** No formal risk acceptance is recorded by this document. The finding remains open.
