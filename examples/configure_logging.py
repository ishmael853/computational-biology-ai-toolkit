"""Example: configure logging in an external application."""

import logging

from bio_toolkit import configure_logging


def main() -> None:
    """Configure toolkit logging and run an example application task."""

    configure_logging(level="INFO", force=True)

    logger = logging.getLogger("example_application")
    logger.info("Computational Biology AI Toolkit integration started.")
    logger.warning("This is an example warning message.")


if __name__ == "__main__":
    main()
