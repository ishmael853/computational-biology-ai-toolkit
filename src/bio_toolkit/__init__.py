"""Public API for the computational biology and AI evaluation toolkit."""

from bio_toolkit.logging_config import configure_logging as configure_logging
from bio_toolkit.ollama_benchmark_runner import (
    run_ollama_benchmark as run_ollama_benchmark,
)

__all__ = [
    "configure_logging",
    "run_ollama_benchmark",
]
