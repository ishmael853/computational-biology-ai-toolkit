import argparse
import json
import logging
import signal
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from typing import Any
from uuid import UUID, uuid4

from bio_toolkit.ai_benchmark_repeatability import (
    analyze_ai_benchmark_repeatability,
)
from bio_toolkit.ai_benchmark_runner import (
    DEFAULT_PROMPT_VERSION,
    run_ai_benchmark,
)
from bio_toolkit.config import SUPPORTED_AI_PROVIDERS, settings
from bio_toolkit.logging_config import configure_logging
from bio_toolkit.provider_factory import (
    check_provider_readiness,
    create_provider,
)

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""

    parser = argparse.ArgumentParser(
        prog="bio-benchmark",
        description=(
            "Run scientific AI benchmarks and analyze benchmark repeatability."
        ),
    )

    parser.add_argument(
        "--provider",
        choices=sorted(SUPPORTED_AI_PROVIDERS),
        default=settings.ai_provider,
        help="AI provider to use (default: configured provider).",
    )

    parser.add_argument(
        "--model",
        default=None,
        help="AI model name (default: configured model for the selected provider).",
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional path to a custom benchmark dataset.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for saving the JSON benchmark report.",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Request timeout in seconds (default: configured provider timeout).",
    )

    parser.add_argument(
        "--prompt-version",
        default=DEFAULT_PROMPT_VERSION,
        help="Benchmark prompt version.",
    )

    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default=settings.log_level,
        help="Application logging level.",
    )

    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser(
        "health",
        help="Check AI provider service and model readiness.",
        description=(
            "Check whether the configured AI provider is reachable "
            "and the requested model is available."
        ),
    )

    repeatability_parser = subparsers.add_parser(
        "repeatability",
        help="Analyze repeatability across multiple benchmark reports.",
        description=(
            "Compare repeated benchmark runs for the same model, "
            "dataset, and prompt version."
        ),
    )

    repeatability_parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="Paths to the individual JSON benchmark reports.",
    )

    repeatability_parser.add_argument(
        "--output",
        dest="repeatability_output",
        type=Path,
        required=True,
        help="Path for saving the JSON repeatability report.",
    )

    experiments_parser = subparsers.add_parser(
        "experiments",
        help="List persisted experiments.",
        description="Retrieve experiment history from the configured database.",
    )
    experiments_parser.add_argument(
        "--limit",
        type=_positive_int,
        default=50,
        help="Maximum number of experiments to return (default: 50).",
    )
    experiments_parser.add_argument(
        "--offset",
        type=_non_negative_int,
        default=0,
        help="Number of experiments to skip (default: 0).",
    )
    experiments_parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Print results as JSON.",
    )

    runs_parser = subparsers.add_parser(
        "runs",
        help="List runs belonging to an experiment.",
        description="Retrieve persisted runs for a specified experiment.",
    )
    runs_parser.add_argument(
        "--experiment-id",
        type=UUID,
        required=True,
        help="UUID of the experiment whose runs should be listed.",
    )
    runs_parser.add_argument(
        "--limit",
        type=_positive_int,
        default=50,
        help="Maximum number of runs to return (default: 50).",
    )
    runs_parser.add_argument(
        "--offset",
        type=_non_negative_int,
        default=0,
        help="Number of runs to skip (default: 0).",
    )
    runs_parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Print results as JSON.",
    )

    worker_parser = subparsers.add_parser(
        "worker",
        help="Process queued experiment runs.",
        description=(
            "Execute queued experiment runs using database-backed worker leases."
        ),
    )
    worker_parser.add_argument(
        "--worker-id",
        default=None,
        help="Worker identifier (default: generated automatically).",
    )
    worker_parser.add_argument(
        "--lease-seconds",
        type=_positive_int,
        default=300,
        help="Worker lease duration in seconds (default: 300).",
    )
    worker_parser.add_argument(
        "--poll-interval",
        type=_positive_int,
        default=5,
        help="Queue polling interval in seconds (default: 5).",
    )
    worker_parser.add_argument(
        "--heartbeat-interval",
        type=_positive_int,
        default=10,
        help="Worker monitoring heartbeat interval in seconds (default: 10).",
    )
    worker_parser.add_argument(
        "--once",
        action="store_true",
        help="Process at most one queued run and exit.",
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare persisted experiment runs and generate a report.",
        description=(
            "Compare completed runs belonging to a persisted experiment "
            "and optionally save a versioned JSON report."
        ),
    )
    compare_parser.add_argument(
        "--experiment-id",
        type=UUID,
        required=True,
        help="UUID of the experiment to compare.",
    )
    compare_parser.add_argument(
        "--output",
        dest="comparison_output",
        type=Path,
        default=None,
        help="Optional path for saving the versioned JSON comparison report.",
    )
    compare_parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Print the complete comparison report as JSON.",
    )

    return parser


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def _read_history_records(
    *,
    limit: int,
    offset: int,
    experiment_id: UUID | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Read experiment history without creating or modifying the schema."""

    try:
        from sqlalchemy.exc import SQLAlchemyError

        from bio_toolkit.persistence.config import load_database_settings
        from bio_toolkit.persistence.database import (
            create_database_engine,
            create_session_factory,
        )
        from bio_toolkit.persistence.repository import ExperimentRepository
    except ImportError as exc:
        raise ValueError(
            "Experiment history requires the optional persistence dependencies. "
            "Install them with: pip install -e .[persistence]"
        ) from exc

    engine = None
    try:
        database_settings = load_database_settings()
        engine = create_database_engine(database_settings)
        session_factory = create_session_factory(engine)

        with session_factory() as session:
            repository = ExperimentRepository(session)

            if experiment_id is None:
                experiment_records = repository.list_experiments(
                    limit=limit,
                    offset=offset,
                )
                return True, [
                    {
                        "id": str(item.id),
                        "name": item.name,
                        "description": item.description,
                        "created_at": item.created_at.isoformat(),
                        "updated_at": item.updated_at.isoformat(),
                    }
                    for item in experiment_records
                ]

            experiment = repository.get_experiment(experiment_id)
            if experiment is None:
                return False, []

            run_records = repository.list_runs(
                experiment_id=experiment_id,
                limit=limit,
                offset=offset,
            )
            return True, [
                {
                    "id": str(item.id),
                    "experiment_id": str(item.experiment_id),
                    "status": item.status,
                    "provider": item.provider,
                    "model_name": item.model_name,
                    "model_version": item.model_version,
                    "dataset_name": item.dataset_name,
                    "dataset_version": item.dataset_version,
                    "prompt_version": item.prompt_version,
                    "report_schema_version": item.report_schema_version,
                    "started_at": (
                        item.started_at.isoformat()
                        if item.started_at is not None
                        else None
                    ),
                    "completed_at": (
                        item.completed_at.isoformat()
                        if item.completed_at is not None
                        else None
                    ),
                    "duration_seconds": item.duration_seconds,
                    "created_at": item.created_at.isoformat(),
                }
                for item in run_records
            ]

    except SQLAlchemyError as exc:
        raise ValueError(
            "Could not read experiment history. Check DATABASE_URL and ensure "
            "database migrations have been applied."
        ) from exc
    finally:
        if engine is not None:
            engine.dispose()


def _run_experiments(args: argparse.Namespace) -> int:
    """List persisted experiments."""

    _, experiments = _read_history_records(
        limit=args.limit,
        offset=args.offset,
    )

    if args.json_output:
        print(json.dumps(experiments, indent=4, ensure_ascii=False))
        return 0

    if not experiments:
        print("No experiments found.")
        return 0

    print("Experiment history")
    print("------------------")
    for item in experiments:
        print(f"ID:          {item['id']}")
        print(f"Name:        {item['name']}")
        print(f"Description: {item['description'] or '-'}")
        print(f"Created:     {item['created_at']}")
        print(f"Updated:     {item['updated_at']}")
        print()

    return 0


def _run_experiment_runs(args: argparse.Namespace) -> int:
    """List runs belonging to a persisted experiment."""

    found, runs = _read_history_records(
        experiment_id=args.experiment_id,
        limit=args.limit,
        offset=args.offset,
    )

    if not found:
        print(f"Experiment not found: {args.experiment_id}")
        return 1

    if args.json_output:
        print(json.dumps(runs, indent=4, ensure_ascii=False))
        return 0

    if not runs:
        print("No runs found for this experiment.")
        return 0

    print(f"Experiment runs: {args.experiment_id}")
    print("----------------------------------------")
    for item in runs:
        print(f"Run ID:    {item['id']}")
        print(f"Status:    {item['status']}")
        print(f"Provider:  {item['provider']}")
        print(f"Model:     {item['model_name']}")
        print(f"Dataset:   {item['dataset_name'] or '-'}")
        print(f"Started:   {item['started_at']}")
        print(f"Completed: {item['completed_at'] or '-'}")
        print(f"Duration:  {item['duration_seconds']}")
        print()

    return 0


def _run_experiment_comparison(args: argparse.Namespace) -> int:
    """Compare persisted experiment runs and optionally export a report."""

    try:
        from sqlalchemy.exc import SQLAlchemyError

        from bio_toolkit.experiment_comparison import (
            compare_persisted_experiment_runs,
        )
        from bio_toolkit.experiment_comparison_reporting import (
            create_experiment_comparison_report,
            save_experiment_comparison_report,
        )
        from bio_toolkit.persistence.config import load_database_settings
        from bio_toolkit.persistence.database import (
            create_database_engine,
            create_session_factory,
        )
    except ImportError as exc:
        raise ValueError(
            "Experiment comparison requires the optional persistence dependencies. "
            "Install them with: pip install -e .[persistence]"
        ) from exc

    engine = None
    try:
        database_settings = load_database_settings()
        engine = create_database_engine(database_settings)
        session_factory = create_session_factory(engine)

        with session_factory() as session:
            comparison_result = compare_persisted_experiment_runs(
                session,
                args.experiment_id,
            )

        report = create_experiment_comparison_report(comparison_result)

    except SQLAlchemyError as exc:
        raise ValueError(
            "Could not compare persisted experiment runs. Check DATABASE_URL "
            "and ensure database migrations have been applied."
        ) from exc
    finally:
        if engine is not None:
            engine.dispose()

    saved_path = None
    if args.comparison_output is not None:
        saved_path = save_experiment_comparison_report(
            report,
            args.comparison_output,
        )

    if args.json_output:
        print(json.dumps(report, indent=4, ensure_ascii=False, allow_nan=False))
        return 0

    if saved_path is not None:
        print(f"Comparison report saved to: {saved_path}")

    comparison = report["comparison"]
    persistence = report["persistence"]

    print("Persisted experiment comparison")
    print("--------------------------------")
    print(f"Experiment:       {report['experiment']['name']}")
    print(f"Experiment ID:    {report['experiment']['id']}")
    print(f"Completed runs:   {persistence['completed_runs']}")
    print(f"Excluded runs:    {persistence['excluded_runs']}")
    print(f"Dataset:          {comparison['dataset']['name']}")
    print(f"Model results:    {comparison['model_count']}")
    print()

    for index, model in enumerate(comparison["model_comparison"], start=1):
        print(f"{index}. {model['provider']} / {model['model_name']}")
        print(f"   Accuracy: {model['accuracy_percentage']}%")
        print(f"   Run ID:   {model['persistence_run_id']}")

    return 0


def _run_health_check(args: argparse.Namespace) -> int:
    """Check provider readiness and print a structured JSON result."""

    readiness = check_provider_readiness(
        model_name=args.model,
        timeout=args.timeout,
    )

    print(
        json.dumps(
            asdict(readiness),
            indent=4,
            ensure_ascii=False,
        )
    )

    return 0 if readiness.status == "ready" else 1


def _run_repeatability_analysis(args: argparse.Namespace) -> int:
    """Load benchmark reports and save their repeatability analysis."""

    reports: list[dict[str, Any]] = []

    for input_path in args.input:
        report_data = json.loads(input_path.read_text(encoding="utf-8"))

        if not isinstance(report_data, dict):
            raise ValueError(
                f"Benchmark report must contain a JSON object: {input_path}"
            )

        reports.append(report_data)

    repeatability_report = analyze_ai_benchmark_repeatability(reports)

    output_path = args.repeatability_output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(repeatability_report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    accuracy = repeatability_report["accuracy"]
    model = repeatability_report["model"]

    print("\nAI benchmark repeatability analysis completed.")
    print("----------------------------------------------")
    print(f"Provider:          {model['provider']}")
    print(f"Model:             {model['model_name']}")
    print(f"Runs analyzed:     {repeatability_report['run_count']}")
    print(f"Mean accuracy:     {accuracy['mean']}%")
    print(f"Median accuracy:   {accuracy['median']}%")
    print(f"Minimum accuracy:  {accuracy['minimum']}%")
    print(f"Maximum accuracy:  {accuracy['maximum']}%")
    print(f"Accuracy range:    {accuracy['range']}")
    print(f"Report saved to:   {output_path}")

    return 0


def _run_worker(args: argparse.Namespace) -> int:
    """Process queued runs and shut down gracefully when requested."""

    processed = 0
    try:
        from sqlalchemy.exc import SQLAlchemyError

        from bio_toolkit.persistence.config import load_database_settings
        from bio_toolkit.persistence.database import (
            create_database_engine,
            create_session_factory,
        )
        from bio_toolkit.persistence.repository import ExperimentRepository
        from bio_toolkit.worker import ExperimentWorker, WorkerMonitor
    except ImportError as exc:
        raise ValueError(
            "Workers require the optional persistence dependencies. "
            "Install them with: pip install -e .[persistence]"
        ) from exc

    engine = None
    monitor = None
    worker_id = args.worker_id or f"worker-{uuid4().hex}"
    shutdown_event = Event()
    previous_handler = signal.getsignal(signal.SIGTERM)
    handler_installed = False

    def request_shutdown(signum: int, frame: Any) -> None:
        shutdown_event.set()

    try:
        signal.signal(signal.SIGTERM, request_shutdown)
        handler_installed = True

        engine = create_database_engine(load_database_settings())
        session_factory = create_session_factory(engine)

        with session_factory() as session:
            recovered = ExperimentRepository(session).recover_stale_runs(
                datetime.now(UTC)
            )
            session.commit()
            if recovered:
                logger.warning("Recovered %s expired experiment runs.", len(recovered))

        monitor = WorkerMonitor(
            session_factory,
            worker_id,
            heartbeat_interval_seconds=getattr(args, "heartbeat_interval", 10),
        )
        monitor.start()

        worker = ExperimentWorker(
            session_factory,
            worker_id,
            lease_seconds=args.lease_seconds,
            monitor=monitor,
        )

        while True:
            if shutdown_event.is_set():
                print(f"Worker stopped. Runs processed: {processed}")
                return 0

            status = worker.run_once()
            if status is None:
                if args.once:
                    print("No queued experiment runs available.")
                    return 0
                if shutdown_event.wait(args.poll_interval):
                    print(f"Worker stopped. Runs processed: {processed}")
                    return 0
                continue

            processed += 1
            print(f"Run processed: status={status}, worker_id={worker_id}")

            if args.once or shutdown_event.is_set():
                print(f"Worker stopped. Runs processed: {processed}")
                return 0

    except KeyboardInterrupt:
        print(f"Worker stopped. Runs processed: {processed}")
        return 0
    except SQLAlchemyError as exc:
        raise ValueError(
            "Worker database operation failed. Check DATABASE_URL and ensure "
            "database migrations have been applied."
        ) from exc
    finally:
        if monitor is not None:
            try:
                monitor.stop()
            except Exception:
                logger.exception("Failed to stop worker monitoring cleanly.")

        if handler_installed:
            signal.signal(signal.SIGTERM, previous_handler)
        if engine is not None:
            engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    """Run a benchmark, health check, or repeatability analysis."""

    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        configure_logging(level=args.log_level)

        if args.command in (None, "health"):
            if args.provider == "gemini":
                default_model = settings.gemini_model
                default_timeout = settings.gemini_timeout
            else:
                default_model = settings.ollama_model
                default_timeout = settings.ollama_timeout

            if args.model is None:
                args.model = default_model
            if args.timeout is None:
                args.timeout = default_timeout

        if args.command == "health":
            return _run_health_check(args)

        if args.command == "repeatability":
            return _run_repeatability_analysis(args)

        if args.command == "experiments":
            return _run_experiments(args)

        if args.command == "runs":
            return _run_experiment_runs(args)

        if args.command == "compare":
            return _run_experiment_comparison(args)

        if args.command == "worker":
            return _run_worker(args)

        provider = create_provider(args.provider)

        report = run_ai_benchmark(
            provider=provider,
            model_name=args.model,
            dataset_path=args.dataset,
            output_path=args.output,
            timeout=args.timeout,
            prompt_version=args.prompt_version,
        )

    except OSError, TypeError, ValueError, NotImplementedError:
        logger.exception("AI benchmark operation failed.")
        return 1

    metadata = report["evaluation_metadata"]
    summary = report["summary"]
    execution = report["execution"]

    print("\nAI benchmark completed successfully.")
    print("-------------------------------------")
    print(f"Provider:          {execution['provider']}")
    print(f"Model:             {execution['model_name']}")
    print(f"Prompt version:    {execution['prompt_version']}")
    print(f"Total test cases:  {summary['total_tests']}")
    print(f"Passed:            {summary['passed']}")
    print(f"Failed:            {summary['failed']}")
    print(f"Score:             {summary['score_percentage']}%")
    print(f"Missing responses: {summary['missing_responses']}")
    print(f"Evaluated at:      {metadata['evaluated_at_utc']}")

    if args.output is not None:
        print(f"Report saved to:   {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
