import json
from pathlib import Path
from typing import Any

from src.bio_toolkit.benchmark_dataset import DATASET_PATH
from src.bio_toolkit.external_model_evaluator import (
    evaluate_model_responses,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

REQUIRED_SUBMISSION_FIELDS = {
    "model_metadata",
    "responses",
}


def load_model_submission(
    submission_path: Path,
) -> dict[str, Any]:
    """Load and validate an external model's JSON submission."""

    if not isinstance(submission_path, Path):
        raise TypeError("submission_path must be a Path object.")

    if not submission_path.exists():
        raise FileNotFoundError(f"Submission file not found: {submission_path}")

    if not submission_path.is_file():
        raise ValueError("Submission path must point to a file.")

    try:
        with submission_path.open(
            "r",
            encoding="utf-8-sig",
        ) as file:
            submission = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON submission: {exc.msg}") from exc

    if not isinstance(submission, dict):
        raise ValueError("Submission must be a JSON object.")

    missing_fields = REQUIRED_SUBMISSION_FIELDS - set(submission)

    if missing_fields:
        raise ValueError(
            f"Submission is missing required fields: "
            f"{', '.join(sorted(missing_fields))}"
        )

    if not isinstance(submission["model_metadata"], dict):
        raise ValueError("model_metadata must be a JSON object.")

    if not isinstance(submission["responses"], list):
        raise ValueError("responses must be a JSON array.")

    return submission


def run_external_benchmark(
    submission_path: Path,
    output_path: Path | None = None,
    dataset_path: Path = DATASET_PATH,
) -> dict[str, Any]:
    """Evaluate a JSON submission and optionally save its report."""

    submission = load_model_submission(submission_path)

    report = evaluate_model_responses(
        model_metadata=submission["model_metadata"],
        responses=submission["responses"],
        dataset_path=dataset_path,
    )

    report["evaluation_metadata"]["submission_file"] = submission_path.name

    if output_path is not None:
        if not isinstance(output_path, Path):
            raise TypeError("output_path must be a Path object.")

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False,
            )

    return report
