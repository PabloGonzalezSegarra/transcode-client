"""Tests for the logging configuration module."""

import logging
import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from transcode_client.logging_config import LoggingConfig, setup_logging


class TestLoggingConfig:
    """Tests for LoggingConfig class."""

    def test_parse_log_level_valid(self) -> None:
        """Test parsing valid log levels."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(log_dir=tmpdir, log_level="DEBUG")
            assert config.log_level == logging.DEBUG

            config = LoggingConfig(log_dir=tmpdir, log_level="INFO")
            assert config.log_level == logging.INFO

            config = LoggingConfig(log_dir=tmpdir, log_level="WARNING")
            assert config.log_level == logging.WARNING

            config = LoggingConfig(log_dir=tmpdir, log_level="ERROR")
            assert config.log_level == logging.ERROR

    def test_parse_log_level_case_insensitive(self) -> None:
        """Test that log level parsing is case insensitive."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(log_dir=tmpdir, log_level="debug")
            assert config.log_level == logging.DEBUG

            config = LoggingConfig(log_dir=tmpdir, log_level="Debug")
            assert config.log_level == logging.DEBUG

    def test_parse_log_level_invalid_defaults_to_info(self) -> None:
        """Test that invalid log level defaults to INFO."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(log_dir=tmpdir, log_level="INVALID")
            assert config.log_level == logging.INFO

    def test_ensure_log_dir_creates_directory(self) -> None:
        """Test that log directory is created if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir) / "logs" / "nested"
            config = LoggingConfig(log_dir=log_dir)
            config._ensure_log_dir()
            assert log_dir.exists()
            assert log_dir.is_dir()

    def test_cleanup_old_logs(self) -> None:
        """Test that old log files are removed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir)
            config = LoggingConfig(
                log_dir=log_dir,
                log_retention_days=3,
                app_name="transcode-client",
            )

            # Create some test log files
            old_log = log_dir / "transcode-client.log.2020-01-01"
            old_log.write_text("old log content")
            # Set modification time to 10 days ago
            old_time = (datetime.now() - timedelta(days=10)).timestamp()
            os.utime(old_log, (old_time, old_time))

            new_log = log_dir / "transcode-client.log"
            new_log.write_text("new log content")

            # Run cleanup
            config._cleanup_old_logs()

            # Old log should be removed, new log should remain
            assert not old_log.exists()
            assert new_log.exists()

    def test_setup_creates_handlers(self) -> None:
        """Test that setup creates console and file handlers."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=tmpdir,
                log_level="INFO",
                app_name="transcode-client",
            )
            config.setup()

            root_logger = logging.getLogger()
            # Should have at least 2 handlers (console and file)
            assert len(root_logger.handlers) >= 2

            # Clean up by removing handlers
            for handler in root_logger.handlers[:]:
                root_logger.removeHandler(handler)

    def test_setup_creates_log_file(self) -> None:
        """Test that setup creates the log file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=tmpdir,
                log_level="INFO",
                app_name="transcode-client",
            )
            config.setup()

            log_file = Path(tmpdir) / "transcode-client.log"
            assert log_file.exists()

            # Clean up
            root_logger = logging.getLogger()
            for handler in root_logger.handlers[:]:
                root_logger.removeHandler(handler)


class TestSetupLogging:
    """Tests for setup_logging convenience function."""

    def test_setup_logging_with_defaults(self) -> None:
        """Test setup_logging with default parameters."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = setup_logging(
                log_dir=tmpdir,
                log_level="INFO",
                app_name="transcode-client",
            )

            assert config.log_level == logging.INFO
            assert config.log_dir == Path(tmpdir)
            assert config.app_name == "transcode-client"

            # Clean up
            root_logger = logging.getLogger()
            for handler in root_logger.handlers[:]:
                root_logger.removeHandler(handler)

    def test_setup_logging_uses_env_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that setup_logging uses environment variables."""
        with tempfile.TemporaryDirectory() as tmpdir:
            monkeypatch.setenv("LOG_DIR", tmpdir)
            monkeypatch.setenv("LOG_LEVEL", "DEBUG")

            config = setup_logging(app_name="transcode-client")

            assert config.log_level == logging.DEBUG
            assert str(config.log_dir) == tmpdir

            # Clean up
            root_logger = logging.getLogger()
            for handler in root_logger.handlers[:]:
                root_logger.removeHandler(handler)

    def test_logging_writes_to_file(self) -> None:
        """Test that log messages are written to file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            setup_logging(
                log_dir=tmpdir,
                log_level="INFO",
                app_name="transcode-client",
            )

            # Write a log message
            test_logger = logging.getLogger("test")
            test_logger.info("Test message")

            # Force flush
            for handler in logging.getLogger().handlers:
                handler.flush()

            # Check log file content
            log_file = Path(tmpdir) / "transcode-client.log"
            content = log_file.read_text()
            assert "Test message" in content

            # Clean up
            root_logger = logging.getLogger()
            for handler in root_logger.handlers[:]:
                root_logger.removeHandler(handler)
