"""Test configuration and fixtures for transcode-client tests."""

import json
from collections.abc import AsyncIterator, Generator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from transcode_client.config import Config
from transcode_client.server import ServerClient
from transcode_client.sftp import SFTPManager
from transcode_client.state import StateManager
from transcode_client.transcode import Transcoder


@pytest.fixture
def sample_config_data(tmp_path: Path) -> dict[str, str | int | None]:
    """Sample configuration data for tests."""
    return {
        "server_url": "http://example-server:8764",
        "ssh_host": "example-server",
        "ssh_port": 22,
        "ssh_user": "transcode",
        "ssh_key_path": None,
        "outbox_remote_path": "/data/outbox",
        "inbox_remote_path": "/data/inbox",
        "work_dir": "/tmp/test_workdir",
        "ffmpeg_quality": 18,
        "listen_host": "0.0.0.0",
        "listen_port": 8765,
        "progress_report_interval_seconds": 60,
        "log_level": "DEBUG",
        "log_dir": str(tmp_path / "logs"),
        "log_retention_days": 3,
    }


@pytest.fixture
def config_file(
    tmp_path: Path,
) -> Generator[Path, None, None]:
    """Create a temporary config file."""
    sample_data = {
        "server_url": "http://example-server:8764",
        "ssh_host": "example-server",
        "ssh_port": 22,
        "ssh_user": "transcode",
        "ssh_key_path": None,
        "outbox_remote_path": "/data/outbox",
        "inbox_remote_path": "/data/inbox",
        "work_dir": str(tmp_path / "workdir"),
        "ffmpeg_quality": 18,
        "listen_host": "0.0.0.0",
        "listen_port": 8765,
        "progress_report_interval_seconds": 60,
        "log_level": "DEBUG",
        "log_dir": str(tmp_path / "logs"),
        "log_retention_days": 3,
    }
    config_path = tmp_path / "config.json"
    with open(config_path, "w") as f:
        json.dump(sample_data, f)
    yield config_path


@pytest.fixture
def config(sample_config_data: dict[str, str | int | None], tmp_path: Path) -> Config:
    """Create a Config object with test values."""
    # Use tmp_path for work_dir and log_dir
    sample_config_data["work_dir"] = str(tmp_path / "workdir")
    sample_config_data["log_dir"] = str(tmp_path / "logs")
    return Config(**sample_config_data)


@pytest.fixture
def state_manager() -> StateManager:
    """Create a fresh StateManager."""
    return StateManager()


@pytest.fixture
def sftp_manager(config: Config) -> SFTPManager:
    """Create an SFTPManager with test config."""
    return SFTPManager(
        host=config.ssh_host,
        port=config.ssh_port,
        user=config.ssh_user,
        key_path=config.ssh_key_path,
    )


@pytest.fixture
def transcoder() -> Transcoder:
    """Create a Transcoder with default quality."""
    return Transcoder(quality=18)


@pytest.fixture
def server_client(config: Config) -> ServerClient:
    """Create a ServerClient with test config."""
    return ServerClient(server_url=config.server_url)


@pytest.fixture
def mock_httpx_client() -> Generator[MagicMock, None, None]:
    """Mock httpx.AsyncClient for server client tests."""
    with patch("transcode_client.server.httpx.AsyncClient") as mock:
        client_instance = AsyncMock()
        mock.return_value = client_instance
        yield client_instance


@pytest.fixture
def mock_paramiko() -> Generator[MagicMock, None, None]:
    """Mock paramiko for SFTP tests."""
    with patch("transcode_client.sftp.paramiko") as mock:
        yield mock


@pytest.fixture
def test_client(
    config: Config,
    state_manager: StateManager,
    sftp_manager: SFTPManager,
    transcoder: Transcoder,
    server_client: ServerClient,
) -> Generator[TestClient, None, None]:
    """Create a test client for the FastAPI app."""
    from transcode_client.api.routes import set_dependencies
    from transcode_client.main import create_app

    # Set up dependencies
    set_dependencies(
        state=state_manager,
        config=config,
        sftp=sftp_manager,
        transcoder=transcoder,
        server_client=server_client,
    )

    app = create_app()

    # Override lifespan to skip GPU checks
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def test_lifespan(app: object) -> AsyncIterator[None]:
        yield

    app.router.lifespan_context = test_lifespan

    with TestClient(app) as client:
        yield client
