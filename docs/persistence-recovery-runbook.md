# Persistence Recovery Runbook

## Scope
Covers database backup and restore, migration recovery, transaction rollback, and interrupted experiment runs. Production uses PostgreSQL through postgresql+psycopg. SQLite is for development and testing.

## Recovery objectives
Proposed targets requiring approval and rehearsal: RPO 24 hours, RTO 4 hours, daily backups, 30-day retention. These are not verified guarantees.

## PostgreSQL backup
Use a trusted machine with PostgreSQL client utilities. Configure credentials through an approved secret manager or libpq credential mechanism. Never put passwords in scripts or source control.

```powershell
$env:PGDATABASE = 'your_database'
$env:PGHOST = 'your_database_host'
$env:PGUSER = 'your_database_user'
$backup = 'backups\vertex-persistence-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.dump'
New-Item -ItemType Directory -Force -Path backups | Out-Null
pg_dump --format=custom --no-owner --file="$backup"
if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL backup failed.' }
```

Store backups off-host, restrict access, encrypt them, and monitor completion.

## PostgreSQL restore
Restore into a separate recovery database, not directly over production. The target database must already exist.

```powershell
$env:RECOVERY_DATABASE_URL = 'postgresql://user@host:5432/recovery_database'
$backup = 'backups\your-backup.dump'
pg_restore --exit-on-error --no-owner --dbname="$env:RECOVERY_DATABASE_URL" "$backup"
if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL restore failed.' }
```

After restore, verify connectivity, run alembic current and alembic check against the recovery database, and validate experiment records, run relationships, reports, and execution metadata.

## SQLite backup and integrity
SQLite backup/restore is covered by automated tests using the SQLite backup API. For live databases, stop writes or use the online backup API. Verify PRAGMA integrity_check returns ok and PRAGMA foreign_key_check returns no rows. Do not rely on an ordinary file copy while writes are active.

## Migration recovery
Before migrations, take a verified backup and review pending changes. Apply with alembic upgrade head; verify with alembic current and alembic check. If a migration fails, stop deployment and inspect schema and Alembic version state. Do not manually delete migration records or tables without a reviewed recovery plan. SQLite migration failure/retry is tested; PostgreSQL migration recovery still needs integration testing.

## Transaction rollback
Repository operations flush but leave transaction ownership to the caller. On failure before commit, roll back and verify records through a fresh session. A successful flush is not a commit.

## Interrupted experiment runs
ExperimentRepository.recover_stale_runs(cutoff) requires a timezone-aware cutoff. It marks old pending or running records as failed and records recovery metadata. Recovery is explicit and does not retry runs. Choose the cutoff carefully to avoid misclassifying legitimate long-running experiments. The caller must commit the transaction.

## Post-recovery validation
Verify database integrity, foreign keys, Alembic version, experiment/run relationships, completed reports, interrupted-run statuses, and application logs. Record the backup identifier, actions, operator, and elapsed time.

## Outstanding work
Rehearse PostgreSQL backup/restore and migration recovery; validate encryption, retention, and off-host storage; measure actual RPO/RTO; document approved recovery credentials and database; test real process interruption. SQLite tests do not prove PostgreSQL recovery. Docker runtime isolation verification remains separate.

## Validation status
SQLite recovery procedures have automated test coverage. PostgreSQL procedures are operational templates and have not yet been validated against a live PostgreSQL deployment.
