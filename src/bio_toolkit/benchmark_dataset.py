import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "evaluation_dataset.json"

VALID_DIFFICULTIES = {"beginner", "intermediate", "advanced"}
VALID_EXPECTED_EXCEPTIONS = {"ValueError"}


def load_evaluation_dataset():
    """Load and validate the structured scientific evaluation dataset."""

    with DATASET_PATH.open("r", encoding="utf-8-sig") as file:
        dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise ValueError("Dataset must be a JSON object.")

    cases = dataset.get("test_cases")

    if not isinstance(cases, list) or not cases:
        raise ValueError("Dataset must contain at least one test case.")

    identifiers = set()

    for case in cases:
        required_fields = {
            "id",
            "name",
            "description",
            "category",
            "difficulty",
            "sequence",
        }

        missing = required_fields - set(case)

        if missing:
            raise ValueError(
                f"Test case is missing fields: {', '.join(sorted(missing))}"
            )

        if case["id"] in identifiers:
            raise ValueError(f"Duplicate test case ID: {case['id']}")

        identifiers.add(case["id"])

        if case["difficulty"] not in VALID_DIFFICULTIES:
            raise ValueError(
                f"Invalid difficulty level in {case['id']}."
            )

        has_expected = "expected" in case
        has_exception = "expected_exception" in case

        if has_expected == has_exception:
            raise ValueError(
                f"{case['id']} must contain exactly one expected outcome."
            )

        if has_exception and (
            case["expected_exception"] not in VALID_EXPECTED_EXCEPTIONS
        ):
            raise ValueError(
                f"Unsupported expected exception in {case['id']}."
            )

    return dataset
