"""Example: create and validate a custom scientific evaluation dataset."""

import json
from pathlib import Path

from bio_toolkit.benchmark_dataset import load_evaluation_dataset


def main() -> None:
    """Create a sample dataset and validate its structure."""

    dataset = {
        "dataset_name": "Custom DNA Evaluation Dataset",
        "dataset_version": "1.0",
        "test_cases": [
            {
                "id": "CUSTOM001",
                "name": "Basic GC Content",
                "description": "Calculate GC content for a short DNA sequence.",
                "category": "GC Content",
                "difficulty": "beginner",
                "sequence": "ATGC",
                "expected": 50.0,
            }
        ],
    }

    dataset_path = Path("outputs/examples/custom_dataset.json")
    dataset_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_path.write_text(
        json.dumps(dataset, indent=4),
        encoding="utf-8",
    )

    validated_dataset = load_evaluation_dataset(dataset_path)

    print("Custom dataset validated successfully.")
    print(f"Dataset: {validated_dataset['dataset_name']}")
    print(f"Version: {validated_dataset['dataset_version']}")
    print(f"Test cases: {len(validated_dataset['test_cases'])}")
    print(f"Dataset path: {dataset_path}")


if __name__ == "__main__":
    main()
