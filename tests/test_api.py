"""Tests for API routes."""

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from transcode_client.config import Config
from transcode_client.server import ServerClient
from transcode_client.sftp import SFTPManager
from transcode_client.state import ClientState, StateManager
from transcode_client.transcode import Transcoder


@pytest.fixture
def api_test_setup(tmp_path: Path) -> dict[str, StateManager | Config | SFTPManager | Transcoder | ServerClient]:
    """Set up components for API testing."""
    config_data = {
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
        "progress_interval_seconds": 60,
    }

    return {
        "state": StateManager(),
        "config": Config(**config_data),
        "sftp": SFTPManager("host", 22, "user"),
        "transcoder": Transcoder(),
        "server_client": ServerClient("http://localhost:8764"),
    }


@pytest.fixture
def app_client(api_test_setup: dict[str, StateManager | Config | SFTPManager | Transcoder | ServerClient]) -> TestClient:
    """Create test client with mocked dependencies."""
    from collections.abc import AsyncIterator
    from contextlib import asynccontextmanager

    from fastapi import FastAPI

    from transcode_client.api.routes import router, set_dependencies

    # Set dependencies
    set_dependencies(
        state=api_test_setup["state"],  # type: ignore
        config=api_test_setup["config"],  # type: ignore
        sftp=api_test_setup["sftp"],  # type: ignore
        transcoder=api_test_setup["transcoder"],  # type: ignore
        server_client=api_test_setup["server_client"],  # type: ignore
    )

    # Create app with no-op lifespan
    @asynccontextmanager
    async def noop_lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield

    app = FastAPI(lifespan=noop_lifespan)
    app.include_router(router)

    return TestClient(app)


class TestHealthEndpoint:
    """Tests for /health endpoint."""

    def test_health_idle(self, app_client: TestClient) -> None:
        """Test health endpoint when idle."""
        response = app_client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["state"] == "idle"
        assert data["current_job_id"] is None
        assert data["current_filename"] is None
        assert data["progress_percent"] == 0.0

    @pytest.mark.asyncio
    async def test_health_busy(
        self,
        app_client: TestClient,
        api_test_setup: dict[str, StateManager | Config | SFTPManager | Transcoder | ServerClient],
    ) -> None:
        """Test health endpoint when busy."""
        state: StateManager = api_test_setup["state"]  # type: ignore
        await state.start_job("test-job", "test.mkv", "/path/test.mkv")
        await state.set_state(ClientState.TRANSCODING)
        await state.update_progress(50.0)

        response = app_client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["state"] == "transcoding"
        assert data["current_job_id"] == "test-job"
        assert data["current_filename"] == "test.mkv"
        assert data["progress_percent"] == 50.0


class TestJobStartEndpoint:
    """Tests for /job/start endpoint."""

    def test_start_job_success(self, app_client: TestClient) -> None:
        """Test starting a job successfully."""
        # Mock the execute_job to not actually run
        with patch("transcode_client.workers.job_worker.execute_job", new_callable=AsyncMock):
            response = app_client.post(
                "/job/start",
                json={
                    "job_id": "test-123",
                    "filename": "movie.mkv",
                    "original_path": "/movies/movie.mkv",
                    "file_size": 1000000,
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["accepted"] is True
        assert data["message"] == "Job started"

    @pytest.mark.asyncio
    async def test_start_job_busy(
        self,
        app_client: TestClient,
        api_test_setup: dict[str, StateManager | Config | SFTPManager | Transcoder | ServerClient],
    ) -> None:
        """Test starting a job when busy."""
        state: StateManager = api_test_setup["state"]  # type: ignore
        await state.start_job("existing-job", "existing.mkv", "/path")

        response = app_client.post(
            "/job/start",
            json={
                "job_id": "new-job",
                "filename": "new.mkv",
                "original_path": "/movies/new.mkv",
                "file_size": 1000000,
            },
        )

        assert response.status_code == 409
        data = response.json()
        assert "busy" in data["detail"].lower()

    def test_start_job_invalid_request(self, app_client: TestClient) -> None:
        """Test starting a job with invalid request."""
        response = app_client.post(
            "/job/start",
            json={
                "job_id": "test-123",
                # Missing required fields
            },
        )

        assert response.status_code == 422

    def test_start_job_invalid_file_size(self, app_client: TestClient) -> None:
        """Test starting a job with invalid file size."""
        response = app_client.post(
            "/job/start",
            json={
                "job_id": "test-123",
                "filename": "movie.mkv",
                "original_path": "/movies/movie.mkv",
                "file_size": 0,  # Invalid: must be > 0
            },
        )

        assert response.status_code == 422
