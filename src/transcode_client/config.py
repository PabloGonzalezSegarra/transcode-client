"""Configuration management for transcode-client."""

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Config(BaseModel):
    """Application configuration loaded from JSON file."""

    server_url: str = Field(..., description="URL of the transcode-server HTTP API")
    ssh_host: str = Field(..., description="SSH host for SFTP connections")
    ssh_port: int = Field(default=22, ge=1, le=65535, description="SSH port")
    ssh_user: str = Field(..., description="SSH username")
    ssh_key_path: str | None = Field(
        default=None, description="Path to SSH private key (None for SSH agent)"
    )
    outbox_remote_path: str = Field(..., description="Remote path to server's outbox directory")
    inbox_remote_path: str = Field(..., description="Remote path to server's inbox directory")
    work_dir: str = Field(default="/data/workdir", description="Local directory for temp files")
    ffmpeg_quality: int = Field(
        default=18, ge=0, le=51, description="CQ value for h264_nvenc (lower = better)"
    )
    listen_host: str = Field(default="0.0.0.0", description="Host to bind HTTP server")
    listen_port: int = Field(default=8765, ge=1, le=65535, description="Port for HTTP server")
    progress_report_interval_seconds: int = Field(
        default=10, ge=1, description="How often to report progress to server (seconds)"
    )
    log_level: str = Field(
        default="INFO",
        description="Log level (DEBUG, INFO, WARNING, ERROR)"
    )
    log_dir: str = Field(
        default="/app/logs",
        description="Directory for log files"
    )
    log_retention_days: int = Field(
        default=3,
        ge=1,
        description="Number of days to retain log files"
    )
    # Timeout and retry settings
    transfer_timeout_seconds: int = Field(
        default=300,
        ge=30,
        description="Timeout for SFTP operations in seconds"
    )
    transfer_retry_count: int = Field(
        default=3,
        ge=1,
        description="Number of retries for failed transfers"
    )
    server_timeout_seconds: int = Field(
        default=30,
        ge=5,
        description="Timeout for server API calls in seconds"
    )
    server_retry_count: int = Field(
        default=5,
        ge=1,
        description="Number of retries for failed server API calls"
    )
    ffmpeg_timeout_seconds: int = Field(
        default=0,
        ge=0,
        description="Timeout for ffmpeg operations (0 = no timeout)"
    )
    ffprobe_timeout_seconds: int = Field(
        default=30,
        ge=5,
        description="Timeout for ffprobe operations in seconds"
    )
    audio_bitrate: str = Field(
        default="640k",
        description="AAC audio bitrate when transcoding non-AAC audio"
    )

    @field_validator("server_url")
    @classmethod
    def validate_server_url(cls, v: str) -> str:
        """Validate that server_url is a valid HTTP URL."""
        if not v.startswith(("http://", "https://")):
            raise ValueError("server_url must start with http:// or https://")
        return v.rstrip("/")

    @field_validator("work_dir")
    @classmethod
    def validate_work_dir(cls, v: str) -> str:
        """Validate work directory path."""
        if not v:
            raise ValueError("work_dir cannot be empty")
        # Normalize the path to prevent path traversal
        normalized = str(Path(v).resolve())
        return normalized

    @property
    def work_dir_path(self) -> Path:
        """Get work directory as Path object."""
        return Path(self.work_dir)

    @property
    def input_dir(self) -> Path:
        """Get input subdirectory path."""
        return self.work_dir_path / "input"

    @property
    def output_dir(self) -> Path:
        """Get output subdirectory path."""
        return self.work_dir_path / "output"


def load_config(config_path: str | None = None) -> Config:
    """Load configuration from JSON file.

    Args:
        config_path: Path to config file. If None, uses CONFIG_PATH env var
                    or defaults to /config/config.json

    Returns:
        Loaded and validated Config object

    Raises:
        FileNotFoundError: If config file doesn't exist
        json.JSONDecodeError: If config file is not valid JSON
        pydantic.ValidationError: If config values are invalid
    """
    if config_path is None:
        config_path = os.environ.get("CONFIG_PATH", "/config/config.json")

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)

    return Config(**data)


def ensure_work_directories(config: Config) -> tuple[Path, Path]:
    """Ensure work directories exist.

    Args:
        config: Application configuration

    Returns:
        Tuple of (input_dir, output_dir) paths
    """
    input_dir = config.input_dir
    output_dir = config.output_dir

    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    return input_dir, output_dir


def cleanup_work_directories(config: Config) -> None:
    """Clean up all files in work directories.

    Args:
        config: Application configuration
    """
    import logging
    logger = logging.getLogger(__name__)

    for directory in [config.input_dir, config.output_dir]:
        if directory.exists():
            for file_path in directory.iterdir():
                try:
                    if file_path.is_file():
                        file_path.unlink()
                    elif file_path.is_dir():
                        # Handle nested directories by removing recursively
                        import shutil
                        shutil.rmtree(file_path, ignore_errors=True)
                except OSError as e:
                    # Log but continue - file may be in use
                    logger.debug("Could not clean up %s: %s", file_path, e)
