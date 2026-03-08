"""Logging configuration with daily rotation and automatic cleanup."""

import logging
import os
from datetime import UTC, datetime, timedelta
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path


class LoggingConfig:
    """Configuration manager for the logging system.

    Provides:
    - Human-readable log formatting
    - Daily log file rotation
    - Automatic cleanup of old log files
    - Configurable log levels
    """

    DEFAULT_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

    def __init__(
        self,
        log_dir: str | Path,
        log_level: str = "INFO",
        log_retention_days: int = 3,
        app_name: str = "transcode-client",
    ) -> None:
        """Initialize logging configuration.

        Args:
            log_dir: Directory to store log files.
            log_level: Minimum log level (DEBUG, INFO, WARNING, ERROR).
            log_retention_days: Number of days to retain old log files.
            app_name: Application name for log file naming.
        """
        self.log_dir = Path(log_dir)
        self.log_level = self._parse_log_level(log_level)
        self.log_retention_days = log_retention_days
        self.app_name = app_name
        self._file_handler: TimedRotatingFileHandler | None = None

    def _parse_log_level(self, level: str) -> int:
        """Parse log level string to logging constant.

        Args:
            level: Log level string (DEBUG, INFO, WARNING, ERROR).

        Returns:
            Logging level constant.
        """
        level_map = {
            "DEBUG": logging.DEBUG,
            "INFO": logging.INFO,
            "WARNING": logging.WARNING,
            "ERROR": logging.ERROR,
        }
        return level_map.get(level.upper(), logging.INFO)

    def _ensure_log_dir(self) -> None:
        """Ensure the log directory exists."""
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def _cleanup_old_logs(self) -> None:
        """Remove log files older than the retention period."""
        if not self.log_dir.exists():
            return

        cutoff_date = datetime.now(UTC) - timedelta(days=self.log_retention_days)

        for log_file in self.log_dir.glob(f"{self.app_name}*.log*"):
            try:
                # Check if file still exists before getting stat
                if not log_file.exists():
                    continue
                # Get file modification time (convert to UTC-aware datetime)
                mtime = datetime.fromtimestamp(log_file.stat().st_mtime, tz=UTC)
                if mtime < cutoff_date:
                    log_file.unlink(missing_ok=True)
                    logging.getLogger(__name__).debug(
                        "Removed old log file: %s", log_file
                    )
            except (OSError, FileNotFoundError):
                # Ignore errors during cleanup (file may have been deleted)
                pass

    def _create_file_handler(self) -> TimedRotatingFileHandler:
        """Create a timed rotating file handler.

        Returns:
            Configured TimedRotatingFileHandler.
        """
        log_file = self.log_dir / f"{self.app_name}.log"

        handler = TimedRotatingFileHandler(
            filename=str(log_file),
            when="midnight",
            interval=1,
            backupCount=self.log_retention_days,
            encoding="utf-8",
        )

        # Set format
        formatter = logging.Formatter(
            fmt=self.DEFAULT_LOG_FORMAT,
            datefmt=self.DEFAULT_DATE_FORMAT,
        )
        handler.setFormatter(formatter)
        handler.setLevel(self.log_level)

        return handler

    def _create_console_handler(self) -> logging.StreamHandler:
        """Create a console handler for stdout.

        Returns:
            Configured StreamHandler.
        """
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt=self.DEFAULT_LOG_FORMAT,
            datefmt=self.DEFAULT_DATE_FORMAT,
        )
        handler.setFormatter(formatter)
        handler.setLevel(self.log_level)
        return handler

    def setup(self) -> None:
        """Set up the logging system.

        This configures the root logger with both file and console handlers.
        Should be called once at application startup.
        """
        self._ensure_log_dir()
        self._cleanup_old_logs()

        # Get root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(self.log_level)

        # Remove existing handlers to avoid duplicates
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)

        # Add console handler
        root_logger.addHandler(self._create_console_handler())

        # Add file handler
        self._file_handler = self._create_file_handler()
        root_logger.addHandler(self._file_handler)

        # Reduce noise from third-party libraries
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
        logging.getLogger("paramiko").setLevel(logging.WARNING)

        logging.getLogger(__name__).info(
            "Logging configured: level=%s, log_dir=%s, retention=%d days",
            logging.getLevelName(self.log_level),
            self.log_dir,
            self.log_retention_days,
        )

    def cleanup(self) -> None:
        """Clean up old log files.

        Can be called periodically or at shutdown.
        """
        self._cleanup_old_logs()


def setup_logging(
    log_dir: str | Path | None = None,
    log_level: str | None = None,
    log_retention_days: int = 3,
    app_name: str = "transcode-client",
) -> LoggingConfig:
    """Set up logging with sensible defaults.

    This is a convenience function that creates and configures a LoggingConfig.

    Args:
        log_dir: Directory for log files. Defaults to /var/log/{app_name} or ./logs.
        log_level: Log level string. Defaults to LOG_LEVEL env var or INFO.
        log_retention_days: Days to retain old logs. Defaults to 3.
        app_name: Application name for log files.

    Returns:
        Configured LoggingConfig instance.
    """
    # Determine log directory
    if log_dir is None:
        log_dir = os.environ.get("LOG_DIR", "./logs")

    # Determine log level
    if log_level is None:
        log_level = os.environ.get("LOG_LEVEL", "INFO")

    config = LoggingConfig(
        log_dir=log_dir,
        log_level=log_level,
        log_retention_days=log_retention_days,
        app_name=app_name,
    )
    config.setup()

    return config
