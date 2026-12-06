import logging

import pytest

from bio_toolkit.logging_config import (
    DATE_FORMAT,
    LOG_FORMAT,
    configure_logging,
)


def test_configure_logging_uses_default_level(capsys):
    configure_logging(force=True)

    logger = logging.getLogger("bio_toolkit.test")
    logger.info("Default logging configuration")

    captured = capsys.readouterr()

    assert "Default logging configuration" in captured.err
    assert logging.getLogger().level == logging.INFO


def test_configure_logging_accepts_custom_level():
    configure_logging(level="DEBUG", force=True)

    assert logging.getLogger().level == logging.DEBUG


@pytest.mark.parametrize(
    "level",
    ["", "INVALID", "TRACE", "verbose"],
)
def test_configure_logging_rejects_invalid_level(level):
    with pytest.raises(ValueError, match="Unsupported logging level"):
        configure_logging(level=level)


def test_configure_logging_applies_expected_format():
    configure_logging(force=True)

    root_logger = logging.getLogger()
    handler = root_logger.handlers[0]
    formatter = handler.formatter

    assert formatter is not None
    assert formatter._fmt == LOG_FORMAT
    assert formatter.datefmt == DATE_FORMAT


def test_configure_logging_force_reconfigures_existing_handlers():
    configure_logging(level="INFO", force=True)
    original_handler = logging.getLogger().handlers[0]

    configure_logging(level="DEBUG", force=True)

    root_logger = logging.getLogger()

    assert root_logger.level == logging.DEBUG
    assert root_logger.handlers[0] is not original_handler
