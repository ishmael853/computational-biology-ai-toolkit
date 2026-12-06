import json
from importlib.resources import files
from pathlib import Path
from typing import Any

DATASET_RESOURCE = files("bio_toolkit").joinpath("data", "evaluation_dataset.json")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "evaluation_dataset.json"

VALID_DIFFICULTIES = {"beginner", "intermediate", "advanced"}
VALID_EXPECTED_EXCEPTIONS = {"ValueError"}

REQUIRED_FIELDS = {
    "id",
    "name",
    "description",
    "category",
    "difficulty",
    "sequence",
}


def load_evaluation_dataset(
    dataset_path: Path | None = None,
) -> dict[str, Any]:
    """Load and validate the structured scientific evaluation dataset."""

    if dataset_path is None:
        with DATASET_RESOURCE.open("r", encoding="utf-8-sig") as file:
            dataset = json.load(file)
    else:
        with dataset_path.open("r", encoding="utf-8-sig") as file:
            dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise ValueError("Dataset must be a JSON object.")

    cases = dataset.get("test_cases")

    if not isinstance(cases, list) or not cases:
        raise ValueError("Dataset must contain at least one test case.")

    identifiers = set()

    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"Test case at index {index} must be a JSON object.")

        missing = REQUIRED_FIELDS - set(case)

        if missing:
            raise ValueError(
                f"Test case is missing fields: {', '.join(sorted(missing))}"
            )

        case_id = case["id"]

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(
                f"Test case at index {index} must have a non-empty string ID."
            )

        if case_id in identifiers:
            raise ValueError(f"Duplicate test case ID: {case_id}")

        identifiers.add(case_id)

        if case["difficulty"] not in VALID_DIFFICULTIES:
            raise ValueError(f"Invalid difficulty level in {case_id}.")

        has_expected = "expected" in case
        has_exception = "expected_exception" in case

        if has_expected == has_exception:
            raise ValueError(f"{case_id} must contain exactly one expected outcome.")

        if has_exception and (
            case["expected_exception"] not in VALID_EXPECTED_EXCEPTIONS
        ):
            raise ValueError(f"Unsupported expected exception in {case_id}.")

    return dataset
