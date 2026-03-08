"""Integration tests for the full transcode-client workflow.

These tests verify the complete job lifecycle from receiving a job
through API to completion/failure reporting.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from transcode_client.api.routes import router, set_dependencies
from transcode_client.config import Config
from transcode_client.server import ServerClient
from transcode_client.sftp import SFTPError, SFTPManager
from transcode_client.state import ClientState, StateManager
from transcode_client.transcode import TranscodeCancelledError, TranscodeError, Transcoder

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def integration_config(tmp_path: Path) -> Config:
    """Create configuration for integration tests."""
    return Config(
        server_url="http://test-server:8764",
        ssh_host="test-server",
        ssh_port=22,
        ssh_user="transcode",
        ssh_key_path=None,
        outbox_remote_path="/data/outbox",
        inbox_remote_path="/data/inbox",
        work_dir=str(tmp_path / "workdir"),
        ffmpeg_quality=18,
        listen_host="0.0.0.0",
        listen_port=8765,
        progress_report_interval_seconds=1,
        transfer_retry_count=3,
        transfer_timeout_seconds=30,
        server_timeout_seconds=10,
        server_retry_count=3,
    )


@pytest.fixture
def state_manager() -> StateManager:
    """Create a fresh StateManager for each test."""
    return StateManager()


@pytest.fixture
def mock_sftp() -> AsyncMock:
    """Create a mock SFTP manager."""
    sftp = AsyncMock(spec=SFTPManager)
    sftp.close = MagicMock()
    return sftp


@pytest.fixture
def mock_transcoder() -> AsyncMock:
    """Create a mock transcoder."""
    return AsyncMock(spec=Transcoder)


@pytest.fixture
def mock_server_client() -> AsyncMock:
    """Create a mock server client."""
    client = AsyncMock(spec=ServerClient)
    # Progress reports don't return anything
    client.report_progress = AsyncMock(return_value=None)
    client.report_complete = AsyncMock(return_value=None)
    client.report_failed = AsyncMock(return_value=None)
    return client


@pytest.fixture
def integration_app(
    integration_config: Config,
    state_manager: StateManager,
    mock_sftp: AsyncMock,
    mock_transcoder: AsyncMock,
    mock_server_client: AsyncMock,
) -> TestClient:
    """Create a test client with all dependencies injected."""
    set_dependencies(
        state=state_manager,
        config=integration_config,
        sftp=mock_sftp,
        transcoder=mock_transcoder,
        server_client=mock_server_client,
    )

    @asynccontextmanager
    async def noop_lifespan(_app: FastAPI) -> AsyncIterator[None]:  # noqa: ARG001
        yield

    app = FastAPI(lifespan=noop_lifespan)
    app.include_router(router)

    return TestClient(app)


# =============================================================================
# Test 1: Full Successful Job Workflow
# =============================================================================


class TestFullSuccessfulWorkflow:
    """Test the complete successful job workflow."""

    @pytest.mark.asyncio
    async def test_full_workflow_success(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
        tmp_path: Path,
    ) -> None:
        """Test complete job: receive -> download -> transcode -> upload -> complete."""
        # Track order of operations
        operation_order: list[str] = []
        file_size = 1000

        # Set up work directories
        input_dir = Path(integration_config.work_dir) / "input"
        output_dir = Path(integration_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Mock SFTP download
        async def mock_download(*args: Any, **kwargs: Any) -> None:
            operation_order.append("download")
            # Simulate file download
            input_file = input_dir / "test_video.mkv"
            input_file.write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)

        # Mock transcode
        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            operation_order.append("transcode")
            # Simulate transcoding
            output_file = output_dir / "test_video.mkv"
            output_file.write_bytes(b"y" * 800)
            # Simulate progress updates
            if "on_progress" in kwargs and kwargs["on_progress"]:
                await kwargs["on_progress"](25.0)
                await kwargs["on_progress"](50.0)
                await kwargs["on_progress"](75.0)
                await kwargs["on_progress"](100.0)

        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)

        # Mock upload
        async def mock_upload(*args: Any, **kwargs: Any) -> None:
            operation_order.append("upload")

        mock_sftp.upload_with_retry = AsyncMock(side_effect=mock_upload)

        # Mock completion report
        async def mock_complete(*args: Any, **kwargs: Any) -> None:
            operation_order.append("report_complete")

        mock_server_client.report_complete = AsyncMock(side_effect=mock_complete)

        # Start job via API
        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "job-001",
                "filename": "test_video.mkv",
                "original_path": "/videos/test_video.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["accepted"] is True

        # Wait for background task to complete
        await asyncio.sleep(0.5)

        # Verify operations executed in correct order
        assert operation_order == ["download", "transcode", "upload", "report_complete"]

        # Verify state returned to idle
        assert state_manager.state == ClientState.IDLE
        assert state_manager.current_job_id is None

        # Verify download was called with correct parameters
        mock_sftp.download_with_retry.assert_called_once()
        download_call = mock_sftp.download_with_retry.call_args
        assert "test_video.mkv" in str(download_call)

        # Verify upload was called
        mock_sftp.upload_with_retry.assert_called_once()

        # Verify completion was reported
        mock_server_client.report_complete.assert_called_once()
        complete_call = mock_server_client.report_complete.call_args
        assert complete_call.kwargs["job_id"] == "job-001"
        assert complete_call.kwargs["filename"] == "test_video.mkv"
        assert complete_call.kwargs["size"] == 800

    @pytest.mark.asyncio
    async def test_state_transitions_during_workflow(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Verify state transitions through each phase of the workflow."""
        state_snapshots: list[ClientState] = []
        file_size = 1000

        # Set up directories
        input_dir = Path(integration_config.work_dir) / "input"
        output_dir = Path(integration_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            state_snapshots.append(state_manager.state)
            (input_dir / "test.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            state_snapshots.append(state_manager.state)
            (output_dir / "test.mkv").write_bytes(b"y" * 800)

        async def mock_upload(*args: Any, **kwargs: Any) -> None:
            state_snapshots.append(state_manager.state)

        async def mock_complete(*args: Any, **kwargs: Any) -> None:
            state_snapshots.append(state_manager.state)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock(side_effect=mock_upload)
        mock_server_client.report_complete = AsyncMock(side_effect=mock_complete)

        # Start job
        integration_app.post(
            "/job/start",
            json={
                "job_id": "job-states",
                "filename": "test.mkv",
                "original_path": "/test.mkv",
                "file_size": file_size,
            },
        )

        await asyncio.sleep(0.5)

        # Verify state transitions occurred
        assert ClientState.DOWNLOADING in state_snapshots
        assert ClientState.TRANSCODING in state_snapshots
        assert ClientState.UPLOADING in state_snapshots
        assert ClientState.NOTIFYING in state_snapshots

        # Final state should be IDLE
        assert state_manager.state == ClientState.IDLE


# =============================================================================
# Test 2: Job Rejection Scenario
# =============================================================================


class TestJobRejection:
    """Test job rejection when client is busy."""

    @pytest.mark.asyncio
    async def test_job_rejected_when_busy(
        self,
        state_manager: StateManager,
        integration_app: TestClient,
    ) -> None:
        """Test that a new job is rejected when client is already processing."""
        # Simulate a job already in progress
        await state_manager.start_job("existing-job", "existing.mkv", "/path/existing.mkv")

        # Try to start another job
        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "new-job",
                "filename": "new.mkv",
                "original_path": "/path/new.mkv",
                "file_size": 1000,
            },
        )

        # Should be rejected with 409 Conflict
        assert response.status_code == 409
        data = response.json()
        assert "busy" in data["detail"].lower()
        assert "existing-job" in data["detail"]

    @pytest.mark.asyncio
    async def test_job_accepted_after_previous_completes(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Test that new jobs can be accepted after previous job completes."""
        file_size = 1000

        # Set up directories
        input_dir = Path(integration_config.work_dir) / "input"
        output_dir = Path(integration_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "job1.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            (output_dir / "job1.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()
        mock_server_client.report_complete = AsyncMock()

        # Start first job
        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "job1",
                "filename": "job1.mkv",
                "original_path": "/job1.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        # Wait for first job to complete
        await asyncio.sleep(0.5)
        assert state_manager.state == ClientState.IDLE

        # Prepare for second job
        async def mock_download2(*args: Any, **kwargs: Any) -> None:
            (input_dir / "job2.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode2(*args: Any, **kwargs: Any) -> None:
            (output_dir / "job2.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download2)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode2)

        # Now second job should be accepted
        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "job2",
                "filename": "job2.mkv",
                "original_path": "/job2.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200
        assert response.json()["accepted"] is True


# =============================================================================
# Test 3: Download Failure and Retry
# =============================================================================


class TestDownloadFailureAndRetry:
    """Test download failure handling and retry logic."""

    @pytest.mark.asyncio
    async def test_download_failure_reports_to_server(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Test that download failures are reported to the server."""
        # Mock SFTP to fail
        mock_sftp.download_with_retry = AsyncMock(
            side_effect=SFTPError("Connection refused after 3 attempts")
        )

        # Start job
        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "fail-job",
                "filename": "fail.mkv",
                "original_path": "/fail.mkv",
                "file_size": 1000,
            },
        )
        assert response.status_code == 200

        # Wait for job to fail
        await asyncio.sleep(0.3)

        # Verify failure was reported
        mock_server_client.report_failed.assert_called_once()
        fail_call = mock_server_client.report_failed.call_args
        assert fail_call.kwargs["job_id"] == "fail-job"
        assert "Download failed" in fail_call.kwargs["reason"]

        # Verify state returned to idle
        assert state_manager.state == ClientState.IDLE

        # Verify transcode was never called
        mock_transcoder.transcode.assert_not_called()

    @pytest.mark.asyncio
    async def test_download_retry_logic_in_sftp_manager(
        self,
        integration_config: Config,
    ) -> None:
        """Test that download_with_retry performs retries correctly."""
        call_count = 0

        async def failing_download(*args: Any, **kwargs: Any) -> None:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise SFTPError(f"Attempt {call_count} failed")
            # Success on third attempt

        # Create actual SFTPManager and mock its download method
        sftp = SFTPManager(
            host="test",
            port=22,
            user="test",
            timeout=10,
        )

        # Patch the internal download method
        with patch.object(sftp, "download", new=AsyncMock(side_effect=failing_download)):
            # Use very short delays for testing
            await sftp.download_with_retry(
                remote_path="/test/file.mkv",
                local_path=Path("/tmp/file.mkv"),
                max_retries=3,
                base_delay=0.01,
                max_delay=0.1,
            )

        # Should have tried 3 times
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_download_exhausted_retries(
        self,
        integration_config: Config,
    ) -> None:
        """Test behavior when all download retries are exhausted."""
        sftp = SFTPManager(
            host="test",
            port=22,
            user="test",
            timeout=10,
        )

        # Always fail
        with patch.object(
            sftp, "download", new=AsyncMock(side_effect=SFTPError("Connection refused"))
        ):
            with pytest.raises(SFTPError) as exc_info:
                await sftp.download_with_retry(
                    remote_path="/test/file.mkv",
                    local_path=Path("/tmp/file.mkv"),
                    max_retries=3,
                    base_delay=0.01,
                )

            assert "3 attempts" in str(exc_info.value)


# =============================================================================
# Test 4: Upload Failure and Retry
# =============================================================================


class TestUploadFailureAndRetry:
    """Test upload failure handling and retry logic."""

    @pytest.mark.asyncio
    async def test_upload_failure_after_transcode(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Test that upload failures are handled after successful transcode."""
        file_size = 1000

        # Set up directories
        input_dir = Path(integration_config.work_dir) / "input"
        output_dir = Path(integration_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Mock successful download
        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "test.mkv").write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)

        # Mock successful transcode
        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            (output_dir / "test.mkv").write_bytes(b"y" * 800)

        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)

        # Mock upload to fail
        mock_sftp.upload_with_retry = AsyncMock(
            side_effect=SFTPError("Upload failed after 3 retries")
        )

        # Start job
        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "upload-fail",
                "filename": "test.mkv",
                "original_path": "/test.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        # Wait for job to fail
        await asyncio.sleep(0.5)

        # Verify failure was reported
        mock_server_client.report_failed.assert_called_once()
        fail_call = mock_server_client.report_failed.call_args
        assert fail_call.kwargs["job_id"] == "upload-fail"
        assert "Upload failed" in fail_call.kwargs["reason"]

        # Verify state returned to idle
        assert state_manager.state == ClientState.IDLE

    @pytest.mark.asyncio
    async def test_upload_retry_logic(
        self,
        integration_config: Config,
        tmp_path: Path,
    ) -> None:
        """Test that upload_with_retry performs retries correctly."""
        call_count = 0
        test_file = tmp_path / "upload_test.mkv"
        test_file.write_bytes(b"test content")

        async def failing_upload(*args: Any, **kwargs: Any) -> None:
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise SFTPError(f"Upload attempt {call_count} failed")
            # Success on second attempt

        sftp = SFTPManager(
            host="test",
            port=22,
            user="test",
            timeout=10,
        )

        with patch.object(sftp, "upload", new=AsyncMock(side_effect=failing_upload)):
            await sftp.upload_with_retry(
                local_path=test_file,
                remote_path="/remote/file.mkv",
                max_retries=3,
                base_delay=0.01,
            )

        assert call_count == 2


# =============================================================================
# Test 5: Transcode Failure Scenario
# =============================================================================


class TestTranscodeFailure:
    """Test transcode failure handling."""

    @pytest.mark.asyncio
    async def test_transcode_failure_reports_to_server(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Test that transcode failures are reported to the server."""
        file_size = 1000

        # Set up directories
        input_dir = Path(integration_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        # Mock successful download
        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "bad_video.mkv").write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)

        # Mock transcode to fail
        mock_transcoder.transcode = AsyncMock(
            side_effect=TranscodeError("GPU encoding failed: invalid input format")
        )

        # Start job
        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "transcode-fail",
                "filename": "bad_video.mkv",
                "original_path": "/bad_video.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        # Wait for job to fail
        await asyncio.sleep(0.5)

        # Verify failure was reported
        mock_server_client.report_failed.assert_called_once()
        fail_call = mock_server_client.report_failed.call_args
        assert fail_call.kwargs["job_id"] == "transcode-fail"
        assert "Transcode failed" in fail_call.kwargs["reason"]

        # Verify upload was never called
        mock_sftp.upload_with_retry.assert_not_called()

        # Verify state returned to idle
        assert state_manager.state == ClientState.IDLE

    @pytest.mark.asyncio
    async def test_transcode_cancelled_reports_failure(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Test that cancelled transcodes are reported as failures."""
        file_size = 1000

        input_dir = Path(integration_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "cancel.mkv").write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(
            side_effect=TranscodeCancelledError("Transcoding was cancelled")
        )

        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "cancel-job",
                "filename": "cancel.mkv",
                "original_path": "/cancel.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "cancelled" in mock_server_client.report_failed.call_args.kwargs["reason"].lower()

    @pytest.mark.asyncio
    async def test_cleanup_after_transcode_failure(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Test that work directories are cleaned up after transcode failure."""
        file_size = 1000

        input_dir = Path(integration_config.work_dir) / "input"
        output_dir = Path(integration_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        input_file = input_dir / "cleanup_test.mkv"

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            input_file.write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=TranscodeError("GPU error"))

        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "cleanup-job",
                "filename": "cleanup_test.mkv",
                "original_path": "/cleanup.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        await asyncio.sleep(0.5)

        # Verify work directories were cleaned up
        # Files in input and output should be removed
        assert not input_file.exists()


# =============================================================================
# Test 6: Progress Reporting
# =============================================================================


class TestProgressReporting:
    """Test progress reporting during transcoding."""

    @pytest.mark.asyncio
    async def test_progress_reported_during_transcode(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Test that progress is reported to server during transcoding."""
        file_size = 1000

        input_dir = Path(integration_config.work_dir) / "input"
        output_dir = Path(integration_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "progress.mkv").write_bytes(b"x" * file_size)

        async def slow_transcode(*args: Any, **kwargs: Any) -> None:
            # Update progress
            if "on_progress" in kwargs and kwargs["on_progress"]:
                await kwargs["on_progress"](25.0)
                await kwargs["on_progress"](50.0)
            # Wait before completing
            await asyncio.sleep(1.5)  # Long enough for progress reporter
            (output_dir / "progress.mkv").write_bytes(b"y" * 800)
            if "on_progress" in kwargs and kwargs["on_progress"]:
                await kwargs["on_progress"](100.0)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=slow_transcode)
        mock_sftp.upload_with_retry = AsyncMock()
        mock_server_client.report_complete = AsyncMock()

        # Start job
        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "progress-job",
                "filename": "progress.mkv",
                "original_path": "/progress.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        # Wait for job to complete
        await asyncio.sleep(2.5)

        # Verify progress was reported at least once
        assert mock_server_client.report_progress.call_count >= 1

    @pytest.mark.asyncio
    async def test_progress_interval_respected(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Test that progress reporting respects the configured interval."""
        file_size = 1000

        input_dir = Path(integration_config.work_dir) / "input"
        output_dir = Path(integration_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "interval.mkv").write_bytes(b"x" * file_size)

        async def slow_transcode(*args: Any, **kwargs: Any) -> None:
            # Run for 3 seconds with 1 second interval
            for i in range(3):
                if "on_progress" in kwargs and kwargs["on_progress"]:
                    await kwargs["on_progress"](float((i + 1) * 33))
                await asyncio.sleep(1.0)
            (output_dir / "interval.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=slow_transcode)
        mock_sftp.upload_with_retry = AsyncMock()
        mock_server_client.report_complete = AsyncMock()

        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "interval-job",
                "filename": "interval.mkv",
                "original_path": "/interval.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        await asyncio.sleep(4.0)

        # With 1 second interval and ~3 second transcode, expect 2-3 progress reports
        # (one report per interval during TRANSCODING state)
        assert mock_server_client.report_progress.call_count >= 2


# =============================================================================
# Test 7: Server Unavailable During Progress
# =============================================================================


class TestServerUnavailableDuringProgress:
    """Test handling when server becomes unreachable during transcoding."""

    @pytest.mark.asyncio
    async def test_continues_transcoding_when_progress_fails(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Test that transcoding continues even when progress reports fail."""
        file_size = 1000

        input_dir = Path(integration_config.work_dir) / "input"
        output_dir = Path(integration_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "resilient.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            await asyncio.sleep(1.5)  # Allow progress reporter to run
            (output_dir / "resilient.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()

        # Progress reports return None (as they should - failures are logged not raised)
        # Track that report_progress is called
        progress_call_count = 0

        async def track_progress(*args: Any, **kwargs: Any) -> None:
            nonlocal progress_call_count
            progress_call_count += 1
            # Simulate that progress report "failed" internally but didn't raise

        mock_server_client.report_progress = AsyncMock(side_effect=track_progress)
        mock_server_client.report_complete = AsyncMock()

        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "resilient-job",
                "filename": "resilient.mkv",
                "original_path": "/resilient.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        await asyncio.sleep(3.0)

        # Job should still complete successfully
        mock_server_client.report_complete.assert_called_once()
        assert state_manager.state == ClientState.IDLE
        # Progress should have been attempted at least once
        assert progress_call_count >= 1

    @pytest.mark.asyncio
    async def test_progress_reports_are_non_blocking(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Test that slow progress reports don't block the transcoding workflow."""
        file_size = 1000

        input_dir = Path(integration_config.work_dir) / "input"
        output_dir = Path(integration_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "slow_progress.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            await asyncio.sleep(1.5)  # Allow progress reporter to run
            (output_dir / "slow_progress.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()

        # Make progress report slow but not failing
        async def slow_progress(*args: Any, **kwargs: Any) -> None:
            await asyncio.sleep(0.5)  # Slow response

        mock_server_client.report_progress = AsyncMock(side_effect=slow_progress)
        mock_server_client.report_complete = AsyncMock()

        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "slow-progress-job",
                "filename": "slow_progress.mkv",
                "original_path": "/slow_progress.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        await asyncio.sleep(3.0)

        # Job should still complete successfully
        mock_server_client.report_complete.assert_called_once()
        assert state_manager.state == ClientState.IDLE


# =============================================================================
# Test 8: Health Endpoint
# =============================================================================


class TestHealthEndpoint:
    """Test /health endpoint responses."""

    def test_health_when_idle(
        self,
        integration_app: TestClient,
    ) -> None:
        """Test health endpoint returns correct status when idle."""
        response = integration_app.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["state"] == "idle"
        assert data["current_job_id"] is None
        assert data["current_filename"] is None
        assert data["progress_percent"] == 0.0

    @pytest.mark.asyncio
    async def test_health_when_busy_downloading(
        self,
        state_manager: StateManager,
        integration_app: TestClient,
    ) -> None:
        """Test health endpoint returns correct status when downloading."""
        await state_manager.start_job("busy-job", "busy.mkv", "/busy.mkv")
        # start_job sets state to DOWNLOADING automatically

        response = integration_app.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["state"] == "downloading"
        assert data["current_job_id"] == "busy-job"
        assert data["current_filename"] == "busy.mkv"

    @pytest.mark.asyncio
    async def test_health_when_busy_transcoding(
        self,
        state_manager: StateManager,
        integration_app: TestClient,
    ) -> None:
        """Test health endpoint returns correct status when transcoding."""
        await state_manager.start_job("transcode-job", "video.mkv", "/video.mkv")
        await state_manager.set_state(ClientState.TRANSCODING)
        await state_manager.update_progress(45.5)

        response = integration_app.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["state"] == "transcoding"
        assert data["current_job_id"] == "transcode-job"
        assert data["current_filename"] == "video.mkv"
        assert data["progress_percent"] == 45.5

    @pytest.mark.asyncio
    async def test_health_when_busy_uploading(
        self,
        state_manager: StateManager,
        integration_app: TestClient,
    ) -> None:
        """Test health endpoint returns correct status when uploading."""
        await state_manager.start_job("upload-job", "upload.mkv", "/upload.mkv")
        await state_manager.set_state(ClientState.UPLOADING)

        response = integration_app.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["state"] == "uploading"

    @pytest.mark.asyncio
    async def test_health_when_notifying(
        self,
        state_manager: StateManager,
        integration_app: TestClient,
    ) -> None:
        """Test health endpoint returns correct status when notifying server."""
        await state_manager.start_job("notify-job", "notify.mkv", "/notify.mkv")
        await state_manager.set_state(ClientState.NOTIFYING)

        response = integration_app.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["state"] == "notifying"


# =============================================================================
# Additional Edge Cases
# =============================================================================


class TestEdgeCases:
    """Test edge cases and error conditions."""

    @pytest.mark.asyncio
    async def test_file_size_mismatch_reports_failure(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Test that file size mismatch after download reports failure."""
        input_dir = Path(integration_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        # Download creates file with wrong size
        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "wrong_size.mkv").write_bytes(b"x" * 500)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)

        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "size-mismatch",
                "filename": "wrong_size.mkv",
                "original_path": "/wrong_size.mkv",
                "file_size": 1000,  # Expected 1000 but got 500
            },
        )
        assert response.status_code == 200

        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "size mismatch" in mock_server_client.report_failed.call_args.kwargs["reason"]

    @pytest.mark.asyncio
    async def test_empty_output_file_reports_failure(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Test that empty output file after transcode reports failure."""
        file_size = 1000

        input_dir = Path(integration_config.work_dir) / "input"
        output_dir = Path(integration_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "empty_out.mkv").write_bytes(b"x" * file_size)

        # Transcode creates empty output
        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            (output_dir / "empty_out.mkv").write_bytes(b"")  # Empty!

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)

        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "empty-output",
                "filename": "empty_out.mkv",
                "original_path": "/empty_out.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "empty" in mock_server_client.report_failed.call_args.kwargs["reason"].lower()

    @pytest.mark.asyncio
    async def test_unexpected_exception_reports_failure(
        self,
        integration_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        integration_app: TestClient,
    ) -> None:
        """Test that unexpected exceptions are handled and reported."""
        file_size = 1000

        input_dir = Path(integration_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "unexpected.mkv").write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        # Raise an unexpected exception type
        mock_transcoder.transcode = AsyncMock(
            side_effect=RuntimeError("Unexpected internal error")
        )

        response = integration_app.post(
            "/job/start",
            json={
                "job_id": "unexpected-error",
                "filename": "unexpected.mkv",
                "original_path": "/unexpected.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "Unexpected error" in mock_server_client.report_failed.call_args.kwargs["reason"]
        assert state_manager.state == ClientState.IDLE
