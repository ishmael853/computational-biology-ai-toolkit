from sqlalchemy import Engine, create_engine, event, inspect
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from bio_toolkit.persistence.config import DatabaseSettings
from bio_toolkit.persistence.models import ExperimentRun


class PersistenceSession(Session):
    """Session enforcing persistence-level experiment invariants."""


@event.listens_for(PersistenceSession, "before_flush")
def protect_completed_reports(
    session: PersistenceSession,
    flush_context: object,
    instances: object,
) -> None:
    for instance in session.dirty:
        if not isinstance(instance, ExperimentRun):
            continue

        state = inspect(instance)
        if not state.persistent:
            continue

        report_changed = state.attrs.report.history.has_changes()
        status_history = state.attrs.status.history

        was_completed = (
            "completed" in status_history.deleted
            if status_history.has_changes()
            else instance.status == "completed"
        )

        if report_changed and was_completed:
            raise ValueError("Completed experiment reports are immutable.")


def create_database_engine(
    settings: DatabaseSettings,
    echo: bool = False,
) -> Engine:
    options: dict[str, object] = {"echo": echo}

    if settings.database_url.drivername == "sqlite":
        options["connect_args"] = {"check_same_thread": False}
        if settings.database_url.database in (None, "", ":memory:"):
            options["poolclass"] = StaticPool
    else:
        options["pool_pre_ping"] = True

    engine = create_engine(settings.database_url, **options)
    if settings.database_url.drivername == "sqlite":
        event.listen(
            engine,
            "connect",
            lambda connection, _: connection.execute("PRAGMA foreign_keys=ON"),
        )
        event.listen(
            engine,
            "begin",
            lambda connection: connection.exec_driver_sql("BEGIN"),
        )
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(
        bind=engine,
        class_=PersistenceSession,
        expire_on_commit=False,
    )
