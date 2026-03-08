"""Tests for job worker module."""

import contextlib
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from transcode_client.config import Config
from transcode_client.server import ServerClient
from transcode_client.sftp import SFTPManager
from transcode_client.state import ClientState, StateManager
from transcode_client.transcode import Transcoder
from transcode_client.workers.job_worker import execute_job, progress_reporter


@pytest.fixture
def job_components(tmp_path: Path) -> dict[str, StateManager | Config | AsyncMock]:
    """Set up components for job worker testing."""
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
        "progress_report_interval_seconds": 1,
    }

    return {
        "state": StateManager(),
        "config": Config(**config_data),
        "sftp": AsyncMock(spec=SFTPManager),
        "transcoder": AsyncMock(spec=Transcoder),
        "server": AsyncMock(spec=ServerClient),
    }


class TestExecuteJob:
    """Tests for execute_job function."""

    @pytest.mark.asyncio
    async def test_execute_job_success(
        self, job_components: dict[str, StateManager | Config | AsyncMock], tmp_path: Path
    ) -> None:
        """Test successful job execution."""
        state: StateManager = job_components["state"]  # type: ignore
        config: Config = job_components["config"]  # type: ignore
        sftp: AsyncMock = job_components["sftp"]  # type: ignore
        transcoder: AsyncMock = job_components["transcoder"]  # type: ignore
        server: AsyncMock = job_components["server"]  # type: ignore

        # Start the job (simulate API call)
        await state.start_job("test-job", "test.mkv", "/path/test.mkv")

        # Set up mocks
        input_path = config.input_dir / "test.mkv"
        output_path = config.output_dir / "test.mkv"

        # Create input dir
        config.input_dir.mkdir(parents=True, exist_ok=True)
        config.output_dir.mkdir(parents=True, exist_ok=True)

        # Mock SFTP download to create input file
        async def mock_download(*args: object, **kwargs: object) -> None:
            input_path.write_bytes(b"x" * 1000)

        sftp.download_with_retry = AsyncMock(side_effect=mock_download)

        # Mock transcoder to create output file
        async def mock_transcode(*args: object, **kwargs: object) -> None:
            output_path.write_bytes(b"y" * 800)
            # Call progress callback if provided
            if "on_progress" in kwargs and kwargs["on_progress"]:
                await kwargs["on_progress"](50.0)
                await kwargs["on_progress"](100.0)

        transcoder.transcode = AsyncMock(side_effect=mock_transcode)

        # Execute job
        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path/test.mkv",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )

        # Verify state transitions
        assert state.state == ClientState.IDLE
        assert state.current_job_id is None

        # Verify calls
        sftp.download_with_retry.assert_called_once()
        transcoder.transcode.assert_called_once()
        sftp.upload_with_retry.assert_called_once()
        server.report_complete.assert_called_once_with(
            job_id="test-job",
            filename="test.mkv",
            size=800,
            max_retries=-1,
        )

    @pytest.mark.asyncio
    async def test_execute_job_download_failure(
        self, job_components: dict[str, StateManager | Config | AsyncMock]
    ) -> None:
        """Test job failure on download error."""
        from transcode_client.sftp import SFTPError

        state: StateManager = job_components["state"]  # type: ignore
        config: Config = job_components["config"]  # type: ignore
        sftp: AsyncMock = job_components["sftp"]  # type: ignore
        transcoder: AsyncMock = job_components["transcoder"]  # type: ignore
        server: AsyncMock = job_components["server"]  # type: ignore

        await state.start_job("test-job", "test.mkv", "/path/test.mkv")

        # Mock SFTP to fail
        sftp.download_with_retry = AsyncMock(side_effect=SFTPError("Connection failed"))

        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path/test.mkv",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )

        # Verify failure reported
        server.report_failed.assert_called_once()
        assert "Download failed" in server.report_failed.call_args[1]["reason"]

        # Verify returned to idle
        assert state.state == ClientState.IDLE

    @pytest.mark.asyncio
    async def test_execute_job_transcode_failure(
        self, job_components: dict[str, StateManager | Config | AsyncMock]
    ) -> None:
        """Test job failure on transcode error."""
        from transcode_client.transcode import TranscodeError

        state: StateManager = job_components["state"]  # type: ignore
        config: Config = job_components["config"]  # type: ignore
        sftp: AsyncMock = job_components["sftp"]  # type: ignore
        transcoder: AsyncMock = job_components["transcoder"]  # type: ignore
        server: AsyncMock = job_components["server"]  # type: ignore

        await state.start_job("test-job", "test.mkv", "/path/test.mkv")

        # Create input dir and mock download
        config.input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: object, **kwargs: object) -> None:
            (config.input_dir / "test.mkv").write_bytes(b"x" * 1000)

        sftp.download_with_retry = AsyncMock(side_effect=mock_download)

        # Mock transcoder to fail
        transcoder.transcode = AsyncMock(side_effect=TranscodeError("GPU error"))

        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path/test.mkv",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )

        # Verify failure reported
        server.report_failed.assert_called_once()
        assert "Transcode failed" in server.report_failed.call_args[1]["reason"]

    @pytest.mark.asyncio
    async def test_execute_job_size_mismatch(
        self, job_components: dict[str, StateManager | Config | AsyncMock]
    ) -> None:
        """Test job failure on file size mismatch."""
        state: StateManager = job_components["state"]  # type: ignore
        config: Config = job_components["config"]  # type: ignore
        sftp: AsyncMock = job_components["sftp"]  # type: ignore
        transcoder: AsyncMock = job_components["transcoder"]  # type: ignore
        server: AsyncMock = job_components["server"]  # type: ignore

        await state.start_job("test-job", "test.mkv", "/path/test.mkv")

        config.input_dir.mkdir(parents=True, exist_ok=True)

        # Download creates file with wrong size
        async def mock_download(*args: object, **kwargs: object) -> None:
            (config.input_dir / "test.mkv").write_bytes(b"x" * 500)  # Wrong size

        sftp.download_with_retry = AsyncMock(side_effect=mock_download)

        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path/test.mkv",
            file_size=1000,  # Expected 1000
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )

        # Verify failure reported
        server.report_failed.assert_called_once()
        assert "size mismatch" in server.report_failed.call_args[1]["reason"]


class TestProgressReporter:
    """Tests for progress_reporter function."""

    @pytest.mark.asyncio
    async def test_progress_reporter_reports_during_transcode(self) -> None:
        """Test progress reporter sends updates during transcoding."""
        state = StateManager()
        server = AsyncMock(spec=ServerClient)

        await state.start_job("test-job", "test.mkv", "/path")
        await state.set_state(ClientState.TRANSCODING)
        await state.update_progress(50.0)

        # Run reporter briefly
        import asyncio

        task = asyncio.create_task(
            progress_reporter("test-job", state, server, interval=0.1)
        )

        # Wait for at least one report
        await asyncio.sleep(0.15)

        # Cancel
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

        # Verify progress was reported
        server.report_progress.assert_called()

    @pytest.mark.asyncio
    async def test_progress_reporter_cancellation(self) -> None:
        """Test progress reporter handles cancellation gracefully."""
        state = StateManager()
        server = AsyncMock(spec=ServerClient)

        import asyncio

        task = asyncio.create_task(
            progress_reporter("test-job", state, server, interval=1.0)
        )

        # Cancel immediately
        task.cancel()

        # Should not raise
        with contextlib.suppress(asyncio.CancelledError):
            await task
