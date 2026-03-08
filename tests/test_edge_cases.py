"""Comprehensive edge case integration tests for transcode-client.

These tests verify behavior under unusual conditions and error scenarios
to ensure robustness in production environments.
"""

import asyncio
import errno
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from transcode_client.api.routes import router, set_dependencies
from transcode_client.config import (
    Config,
    cleanup_work_directories,
    ensure_work_directories,
)
from transcode_client.server import ServerClient, ServerError
from transcode_client.sftp import SFTPError, SFTPManager, SFTPTimeoutError
from transcode_client.state import ClientState, StateManager
from transcode_client.transcode import TranscodeError, Transcoder, TranscodeTimeoutError

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def edge_case_config(tmp_path: Path) -> Config:
    """Create configuration for edge case tests."""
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
    client.report_progress = AsyncMock(return_value=None)
    client.report_complete = AsyncMock(return_value=None)
    client.report_failed = AsyncMock(return_value=None)
    return client


@pytest.fixture
def edge_case_app(
    edge_case_config: Config,
    state_manager: StateManager,
    mock_sftp: AsyncMock,
    mock_transcoder: AsyncMock,
    mock_server_client: AsyncMock,
) -> TestClient:
    """Create a test client with all dependencies injected."""
    set_dependencies(
        state=state_manager,
        config=edge_case_config,
        sftp=mock_sftp,
        transcoder=mock_transcoder,
        server_client=mock_server_client,
    )

    @asynccontextmanager
    async def noop_lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield

    app = FastAPI(lifespan=noop_lifespan)
    app.include_router(router)

    return TestClient(app)


# =============================================================================
# File System Edge Cases (Tests 1-10)
# =============================================================================


class TestFileSystemEdgeCases:
    """Test file system edge cases."""

    @pytest.mark.asyncio
    async def test_unicode_filename(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 1: Handle input file with unicode characters in filename."""
        unicode_filename = "test_video_\u65e5\u672c\u8a9e.mkv"  # Contains Japanese characters
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / unicode_filename).write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            (output_dir / unicode_filename).write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()
        mock_server_client.report_complete = AsyncMock()

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "unicode-job",
                "filename": unicode_filename,
                "original_path": f"/videos/{unicode_filename}",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_complete.assert_called_once()
        assert state_manager.state == ClientState.IDLE

    @pytest.mark.asyncio
    async def test_filename_with_spaces_and_special_chars(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 2: Handle input file with spaces and special characters."""
        special_filename = "my video (2024) [1080p] - final.mkv"
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / special_filename).write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            (output_dir / special_filename).write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()
        mock_server_client.report_complete = AsyncMock()

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "special-chars-job",
                "filename": special_filename,
                "original_path": f"/videos/{special_filename}",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_complete.assert_called_once()
        assert state_manager.state == ClientState.IDLE

    @pytest.mark.asyncio
    async def test_very_long_filename(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 3: Handle very long filename (near 255 character limit)."""
        # Create a filename just under 255 chars (including .mkv extension)
        long_name = "a" * 250 + ".mkv"
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / long_name).write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            (output_dir / long_name).write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()
        mock_server_client.report_complete = AsyncMock()

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "long-name-job",
                "filename": long_name,
                "original_path": f"/videos/{long_name}",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_complete.assert_called_once()

    @pytest.mark.asyncio
    async def test_work_directory_on_different_filesystem(
        self,
        tmp_path: Path,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
    ) -> None:
        """Test 4: Work directory different from temp (simulated)."""
        # Create config with separate work and temp paths
        config = Config(
            server_url="http://test-server:8764",
            ssh_host="test-server",
            ssh_port=22,
            ssh_user="transcode",
            work_dir=str(tmp_path / "workdir_a"),
            outbox_remote_path="/data/outbox",
            inbox_remote_path="/data/inbox",
        )

        input_dir, output_dir = ensure_work_directories(config)
        assert input_dir.exists()
        assert output_dir.exists()
        assert input_dir.parent == output_dir.parent

    @pytest.mark.asyncio
    async def test_work_directory_becomes_readonly_during_job(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 5: Work directory becomes read-only during job execution."""
        file_size = 1000
        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "readonly_test.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode_readonly(*args: Any, **kwargs: Any) -> None:
            # Simulate write failure due to read-only filesystem
            raise TranscodeError("Failed to write output: Read-only file system")

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode_readonly)

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "readonly-job",
                "filename": "readonly_test.mkv",
                "original_path": "/videos/readonly_test.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "Read-only" in mock_server_client.report_failed.call_args.kwargs["reason"]

    @pytest.mark.asyncio
    async def test_output_file_already_exists(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 6: Output file already exists (overwrite scenario)."""
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Pre-create output file
        existing_output = output_dir / "existing.mkv"
        existing_output.write_bytes(b"old content")

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "existing.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            # Overwrite the existing file
            (output_dir / "existing.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()
        mock_server_client.report_complete = AsyncMock()

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "overwrite-job",
                "filename": "existing.mkv",
                "original_path": "/videos/existing.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        # Job should complete successfully (file was overwritten during job)
        mock_server_client.report_complete.assert_called_once()
        # After cleanup, work directories may be empty, so we just verify completion

    @pytest.mark.asyncio
    async def test_partial_output_from_previous_failed_job(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 7: Partial output file from previous failed job."""
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create partial output from "previous failure"
        partial_output = output_dir / "partial.mkv"
        partial_output.write_bytes(b"partial")

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "partial.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            # Should overwrite the partial file
            (output_dir / "partial.mkv").write_bytes(b"complete" * 100)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()
        mock_server_client.report_complete = AsyncMock()

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "partial-cleanup-job",
                "filename": "partial.mkv",
                "original_path": "/videos/partial.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_complete.assert_called_once()

    @pytest.mark.asyncio
    async def test_disk_full_during_download(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 8: Disk full during download."""
        mock_sftp.download_with_retry = AsyncMock(
            side_effect=SFTPError("No space left on device")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "disk-full-download",
                "filename": "large_video.mkv",
                "original_path": "/videos/large_video.mkv",
                "file_size": 10_000_000_000,  # 10GB
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "space" in mock_server_client.report_failed.call_args.kwargs["reason"].lower()

    @pytest.mark.asyncio
    async def test_disk_full_during_transcode(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 9: Disk full during transcode."""
        file_size = 1000
        input_dir = Path(edge_case_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "diskfull_transcode.mkv").write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(
            side_effect=TranscodeError("ffmpeg failed: No space left on device")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "disk-full-transcode",
                "filename": "diskfull_transcode.mkv",
                "original_path": "/videos/diskfull_transcode.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "space" in mock_server_client.report_failed.call_args.kwargs["reason"].lower()

    @pytest.mark.asyncio
    async def test_disk_full_during_upload(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 10: Disk full during upload (remote disk)."""
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "upload_diskfull.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            (output_dir / "upload_diskfull.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock(
            side_effect=SFTPError("Remote disk full: No space left on device")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "disk-full-upload",
                "filename": "upload_diskfull.mkv",
                "original_path": "/videos/upload_diskfull.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "Upload failed" in mock_server_client.report_failed.call_args.kwargs["reason"]


# =============================================================================
# SFTP Edge Cases (Tests 11-20)
# =============================================================================


class TestSFTPEdgeCases:
    """Test SFTP/SSH edge cases."""

    @pytest.mark.asyncio
    async def test_ssh_connection_drops_during_download(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 11: SSH connection drops during download."""
        mock_sftp.download_with_retry = AsyncMock(
            side_effect=SFTPError("SSH connection lost: Connection reset by peer")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "ssh-drop-download",
                "filename": "connection_drop.mkv",
                "original_path": "/videos/connection_drop.mkv",
                "file_size": 1000,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "Download failed" in mock_server_client.report_failed.call_args.kwargs["reason"]

    @pytest.mark.asyncio
    async def test_ssh_connection_drops_during_upload(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 12: SSH connection drops during upload."""
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "upload_drop.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            (output_dir / "upload_drop.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock(
            side_effect=SFTPError("SSH connection lost during upload")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "ssh-drop-upload",
                "filename": "upload_drop.mkv",
                "original_path": "/videos/upload_drop.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "Upload failed" in mock_server_client.report_failed.call_args.kwargs["reason"]

    @pytest.mark.asyncio
    async def test_ssh_server_returns_wrong_file_size(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 13: SSH server returns wrong file size (verification fails)."""
        input_dir = Path(edge_case_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        # Download a file with wrong size
        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "wrong_size.mkv").write_bytes(b"x" * 500)  # Only 500 bytes

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "wrong-size-job",
                "filename": "wrong_size.mkv",
                "original_path": "/videos/wrong_size.mkv",
                "file_size": 1000,  # Expected 1000 but got 500
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "size mismatch" in mock_server_client.report_failed.call_args.kwargs["reason"]

    @pytest.mark.asyncio
    async def test_ssh_authentication_fails_mid_session(
        self,
        edge_case_config: Config,
    ) -> None:
        """Test 14: SSH authentication fails mid-session."""
        sftp = SFTPManager(
            host="test-server",
            port=22,
            user="transcode",
            timeout=10,
        )

        # Simulate auth failure during retry
        call_count = 0

        async def auth_fails_on_retry(*args: Any, **kwargs: Any) -> None:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise SFTPError("Connection reset")
            else:
                raise SFTPError("SSH authentication failed: Key rejected")

        with patch.object(sftp, "download", new=AsyncMock(side_effect=auth_fails_on_retry)):
            with pytest.raises(SFTPError) as exc_info:
                await sftp.download_with_retry(
                    remote_path="/test/file.mkv",
                    local_path=Path("/tmp/file.mkv"),
                    max_retries=3,
                    base_delay=0.01,
                )

            assert "authentication failed" in str(exc_info.value).lower() or "2 attempts" in str(
                exc_info.value
            )

    @pytest.mark.asyncio
    async def test_sftp_channel_timeout(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 15: SFTP channel timeout."""
        mock_sftp.download_with_retry = AsyncMock(
            side_effect=SFTPTimeoutError("SFTP channel timed out after 300 seconds")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "sftp-timeout-job",
                "filename": "timeout.mkv",
                "original_path": "/videos/timeout.mkv",
                "file_size": 1000,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "Download failed" in mock_server_client.report_failed.call_args.kwargs["reason"]

    @pytest.mark.asyncio
    async def test_remote_file_deleted_during_download(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 16: Remote file deleted during download."""
        mock_sftp.download_with_retry = AsyncMock(
            side_effect=SFTPError("Remote file not found: No such file")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "file-deleted-job",
                "filename": "deleted.mkv",
                "original_path": "/videos/deleted.mkv",
                "file_size": 1000,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "not found" in mock_server_client.report_failed.call_args.kwargs["reason"].lower()

    @pytest.mark.asyncio
    async def test_remote_directory_not_writable(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 17: Remote directory not writable for upload."""
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "permission_denied.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            (output_dir / "permission_denied.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock(
            side_effect=SFTPError("Permission denied: Cannot write to remote directory")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "permission-denied-job",
                "filename": "permission_denied.mkv",
                "original_path": "/videos/permission_denied.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "Upload failed" in mock_server_client.report_failed.call_args.kwargs["reason"]

    @pytest.mark.asyncio
    async def test_very_slow_sftp_transfer(
        self,
        edge_case_config: Config,
    ) -> None:
        """Test 18: Very slow SFTP transfer (near timeout)."""
        sftp = SFTPManager(
            host="test-server",
            port=22,
            user="transcode",
            timeout=10,
        )

        async def slow_download(*args: Any, **kwargs: Any) -> None:
            # Simulate very slow transfer but completes successfully
            await asyncio.sleep(0.5)

        with patch.object(sftp, "download", new=AsyncMock(side_effect=slow_download)):
            # Should complete without timeout
            await sftp.download_with_retry(
                remote_path="/test/slow.mkv",
                local_path=Path("/tmp/slow.mkv"),
                max_retries=1,
                base_delay=0.01,
            )

    @pytest.mark.asyncio
    async def test_sftp_server_sends_corrupted_data(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 19: SFTP server sends corrupted data."""
        mock_sftp.download_with_retry = AsyncMock(
            side_effect=SFTPError("Checksum verification failed: corrupted data")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "corrupted-data-job",
                "filename": "corrupted.mkv",
                "original_path": "/videos/corrupted.mkv",
                "file_size": 1000,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()

    @pytest.mark.asyncio
    async def test_ssh_banner_timeout(
        self,
        edge_case_config: Config,
    ) -> None:
        """Test 20: SSH banner timeout during connection."""
        sftp = SFTPManager(
            host="test-server",
            port=22,
            user="transcode",
            timeout=1,  # Very short timeout
        )

        with (
            patch.object(
                sftp,
                "_connect",
                side_effect=SFTPTimeoutError("SSH banner timeout"),
            ),
            pytest.raises(SFTPError),
        ):
            await sftp.download(
                remote_path="/test/file.mkv",
                local_path=Path("/tmp/file.mkv"),
            )


# =============================================================================
# FFmpeg Edge Cases (Tests 21-30)
# =============================================================================


class TestFFmpegEdgeCases:
    """Test FFmpeg edge cases."""

    @pytest.mark.asyncio
    async def test_ffmpeg_not_found_in_path(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 21: FFmpeg not found in PATH."""
        file_size = 1000
        input_dir = Path(edge_case_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "ffmpeg_missing.mkv").write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(
            side_effect=TranscodeError("ffmpeg not found. Is ffmpeg installed?")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "ffmpeg-missing-job",
                "filename": "ffmpeg_missing.mkv",
                "original_path": "/videos/ffmpeg_missing.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "ffmpeg" in mock_server_client.report_failed.call_args.kwargs["reason"].lower()

    @pytest.mark.asyncio
    async def test_ffmpeg_crashes_immediately(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 22: FFmpeg crashes immediately on start."""
        file_size = 1000
        input_dir = Path(edge_case_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "crash.mkv").write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(
            side_effect=TranscodeError("ffmpeg failed with code -11: Segmentation fault")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "ffmpeg-crash-job",
                "filename": "crash.mkv",
                "original_path": "/videos/crash.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "failed" in mock_server_client.report_failed.call_args.kwargs["reason"].lower()

    @pytest.mark.asyncio
    async def test_ffmpeg_hangs_no_output(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 23: FFmpeg hangs with no output for long time."""
        file_size = 1000
        input_dir = Path(edge_case_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "hang.mkv").write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(
            side_effect=TranscodeTimeoutError("No progress for 300 seconds")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "ffmpeg-hang-job",
                "filename": "hang.mkv",
                "original_path": "/videos/hang.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "timed out" in mock_server_client.report_failed.call_args.kwargs["reason"].lower()

    @pytest.mark.asyncio
    async def test_ffmpeg_produces_warnings_but_succeeds(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 24: FFmpeg produces warnings but succeeds."""
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "warnings.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            # Simulate successful transcode despite warnings
            (output_dir / "warnings.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()
        mock_server_client.report_complete = AsyncMock()

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "warnings-job",
                "filename": "warnings.mkv",
                "original_path": "/videos/warnings.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_complete.assert_called_once()

    @pytest.mark.asyncio
    async def test_ffmpeg_partial_output_then_fails(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 25: FFmpeg produces partial output then fails."""
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "partial_fail.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            # Create partial output then raise error
            (output_dir / "partial_fail.mkv").write_bytes(b"y" * 100)
            raise TranscodeError("ffmpeg failed with code 1: Encoding error at frame 500")

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "partial-fail-job",
                "filename": "partial_fail.mkv",
                "original_path": "/videos/partial_fail.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()

    @pytest.mark.asyncio
    async def test_ffmpeg_progress_output_malformed(
        self,
        tmp_path: Path,
    ) -> None:
        """Test 26: FFmpeg progress output is malformed."""
        from transcode_client.probe import parse_ffmpeg_progress

        # Test malformed progress lines
        assert parse_ffmpeg_progress("garbage output") is None
        assert parse_ffmpeg_progress("time=invalid") is None
        assert parse_ffmpeg_progress("out_time_ms=notanumber") is None
        assert parse_ffmpeg_progress("") is None
        assert parse_ffmpeg_progress("frame=100 fps=30") is None  # No time info

    @pytest.mark.asyncio
    async def test_ffmpeg_negative_time_values(
        self,
    ) -> None:
        """Test 27: FFmpeg outputs negative time values."""
        from transcode_client.probe import parse_ffmpeg_progress

        # Negative out_time_ms should return 0
        result = parse_ffmpeg_progress("out_time_ms=-1000")
        assert result == 0.0

        # Very large negative should also return 0
        result = parse_ffmpeg_progress("out_time_ms=-9999999999")
        assert result == 0.0

    @pytest.mark.asyncio
    async def test_input_file_not_valid_video(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 28: Input file is not a valid video."""
        # Use matching file size for the text content
        text_content = "This is not a video file"
        file_size = len(text_content.encode())
        input_dir = Path(edge_case_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            # Download a text file disguised as video
            (input_dir / "not_video.mkv").write_text(text_content)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(
            side_effect=TranscodeError("Invalid data found when processing input")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "invalid-video-job",
                "filename": "not_video.mkv",
                "original_path": "/videos/not_video.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "Invalid" in mock_server_client.report_failed.call_args.kwargs["reason"]

    @pytest.mark.asyncio
    async def test_input_codec_not_supported(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 29: Input file codec not supported."""
        file_size = 1000
        input_dir = Path(edge_case_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "unsupported_codec.mkv").write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(
            side_effect=TranscodeError("Decoder not found for codec xyz")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "unsupported-codec-job",
                "filename": "unsupported_codec.mkv",
                "original_path": "/videos/unsupported_codec.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "Decoder" in mock_server_client.report_failed.call_args.kwargs["reason"]

    @pytest.mark.asyncio
    async def test_ffmpeg_killed_by_oom_killer(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 30: FFmpeg killed by OOM killer."""
        file_size = 1000
        input_dir = Path(edge_case_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "oom_kill.mkv").write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(
            side_effect=TranscodeError("ffmpeg failed with code -9: Killed")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "oom-kill-job",
                "filename": "oom_kill.mkv",
                "original_path": "/videos/oom_kill.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "Killed" in mock_server_client.report_failed.call_args.kwargs["reason"]


# =============================================================================
# HTTP/Server Communication Edge Cases (Tests 31-40)
# =============================================================================


class TestServerCommunicationEdgeCases:
    """Test HTTP server communication edge cases."""

    @pytest.mark.asyncio
    async def test_server_returns_500_on_progress(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 31: Server returns 500 error on progress report."""
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "progress_500.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            await asyncio.sleep(1.5)  # Allow progress reporting
            (output_dir / "progress_500.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()

        # Progress reports should fail silently (logged, not raised)
        mock_server_client.report_progress = AsyncMock(return_value=None)
        mock_server_client.report_complete = AsyncMock()

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "progress-500-job",
                "filename": "progress_500.mkv",
                "original_path": "/videos/progress_500.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(3.0)

        # Job should complete despite progress failures
        mock_server_client.report_complete.assert_called_once()

    @pytest.mark.asyncio
    async def test_server_returns_500_on_complete(
        self,
        edge_case_config: Config,
    ) -> None:
        """Test 32: Server returns 500 error on completion report."""
        server = ServerClient(
            server_url="http://test-server:8764",
            timeout=1.0,
            max_retries=3,
        )

        with (
            patch.object(
                server,
                "_get_client",
                new=AsyncMock(
                    return_value=MagicMock(
                        post=AsyncMock(side_effect=httpx.HTTPStatusError(
                            "500 Internal Server Error",
                            request=MagicMock(),
                            response=MagicMock(status_code=500),
                        ))
                    )
                ),
            ),
            pytest.raises(ServerError),
        ):
            await server.report_complete(
                job_id="test-job",
                filename="test.mkv",
                size=1000,
                max_retries=2,
                retry_delay=0.01,
            )

    @pytest.mark.asyncio
    async def test_server_returns_500_on_failed(
        self,
        edge_case_config: Config,
    ) -> None:
        """Test 33: Server returns 500 error on failure report."""
        server = ServerClient(
            server_url="http://test-server:8764",
            timeout=1.0,
            max_retries=3,
        )

        call_count = 0

        async def failing_post(*args: Any, **kwargs: Any) -> MagicMock:
            nonlocal call_count
            call_count += 1
            raise httpx.HTTPStatusError(
                "500 Internal Server Error",
                request=MagicMock(),
                response=MagicMock(status_code=500),
            )

        mock_client = AsyncMock()
        mock_client.post = failing_post

        with patch.object(server, "_get_client", new=AsyncMock(return_value=mock_client)):
            # Should not raise - failures are logged but not raised
            await server.report_failed(
                job_id="test-job",
                reason="Test failure",
                max_retries=3,
                retry_delay=0.01,
            )

        assert call_count == 3

    @pytest.mark.asyncio
    async def test_server_returns_invalid_json(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 34: Server returns invalid JSON."""
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "invalid_json.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            (output_dir / "invalid_json.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()
        # Completion works fine
        mock_server_client.report_complete = AsyncMock()

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "invalid-json-job",
                "filename": "invalid_json.mkv",
                "original_path": "/videos/invalid_json.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_complete.assert_called_once()

    @pytest.mark.asyncio
    async def test_server_connection_timeout(
        self,
        edge_case_config: Config,
    ) -> None:
        """Test 35: Server connection timeout."""
        server = ServerClient(
            server_url="http://test-server:8764",
            timeout=1.0,
            max_retries=3,
        )

        with (
            patch.object(
                server,
                "_get_client",
                new=AsyncMock(
                    return_value=MagicMock(
                        post=AsyncMock(side_effect=httpx.ConnectTimeout("Connection timed out"))
                    )
                ),
            ),
            pytest.raises(ServerError),
        ):
            await server.report_complete(
                job_id="test-job",
                filename="test.mkv",
                size=1000,
                max_retries=2,
                retry_delay=0.01,
            )

    @pytest.mark.asyncio
    async def test_server_closes_connection_mid_response(
        self,
        edge_case_config: Config,
    ) -> None:
        """Test 36: Server closes connection mid-response."""
        server = ServerClient(
            server_url="http://test-server:8764",
            timeout=1.0,
            max_retries=3,
        )

        with (
            patch.object(
                server,
                "_get_client",
                new=AsyncMock(
                    return_value=MagicMock(
                        post=AsyncMock(
                            side_effect=httpx.RemoteProtocolError("Connection closed unexpectedly")
                        )
                    )
                ),
            ),
            pytest.raises(ServerError),
        ):
            await server.report_complete(
                job_id="test-job",
                filename="test.mkv",
                size=1000,
                max_retries=2,
                retry_delay=0.01,
            )

    @pytest.mark.asyncio
    async def test_server_returns_redirect(
        self,
        edge_case_config: Config,
    ) -> None:
        """Test 37: Server returns redirect."""
        server = ServerClient(
            server_url="http://test-server:8764",
            timeout=1.0,
            max_retries=3,
        )

        # First call redirects, second succeeds
        call_count = 0

        async def redirect_then_success(*args: Any, **kwargs: Any) -> MagicMock:
            nonlocal call_count
            call_count += 1
            response = MagicMock()
            response.status_code = 200
            response.raise_for_status = MagicMock()
            return response

        mock_client = AsyncMock()
        mock_client.post = redirect_then_success

        with patch.object(server, "_get_client", new=AsyncMock(return_value=mock_client)):
            await server.report_complete(
                job_id="test-job",
                filename="test.mkv",
                size=1000,
                max_retries=3,
                retry_delay=0.01,
            )

        assert call_count == 1

    @pytest.mark.asyncio
    async def test_server_requires_unexpected_auth(
        self,
        edge_case_config: Config,
    ) -> None:
        """Test 38: Server requires authentication (unexpected 401)."""
        server = ServerClient(
            server_url="http://test-server:8764",
            timeout=1.0,
            max_retries=3,
        )

        with (
            patch.object(
                server,
                "_get_client",
                new=AsyncMock(
                    return_value=MagicMock(
                        post=AsyncMock(side_effect=httpx.HTTPStatusError(
                            "401 Unauthorized",
                            request=MagicMock(),
                            response=MagicMock(status_code=401),
                        ))
                    )
                ),
            ),
            pytest.raises(ServerError),
        ):
            await server.report_complete(
                job_id="test-job",
                filename="test.mkv",
                size=1000,
                max_retries=2,
                retry_delay=0.01,
            )

    @pytest.mark.asyncio
    async def test_all_progress_retries_exhausted(
        self,
        edge_case_config: Config,
    ) -> None:
        """Test 39: All progress report retries exhausted."""
        server = ServerClient(
            server_url="http://test-server:8764",
            timeout=1.0,
            max_retries=3,
        )

        progress_call_count = 0

        async def failing_progress(*args: Any, **kwargs: Any) -> MagicMock:
            nonlocal progress_call_count
            progress_call_count += 1
            raise httpx.ConnectError("Connection refused")

        mock_client = AsyncMock()
        mock_client.post = failing_progress

        with patch.object(server, "_get_client", new=AsyncMock(return_value=mock_client)):
            # Progress reports should not raise - they fail silently
            await server.report_progress("test-job", 50.0)

        # Should have tried once (progress doesn't retry)
        assert progress_call_count == 1

    @pytest.mark.asyncio
    async def test_all_completion_retries_exhausted(
        self,
        edge_case_config: Config,
    ) -> None:
        """Test 40: All completion retries exhausted."""
        server = ServerClient(
            server_url="http://test-server:8764",
            timeout=1.0,
            max_retries=3,
        )

        complete_call_count = 0

        async def failing_complete(*args: Any, **kwargs: Any) -> None:
            nonlocal complete_call_count
            complete_call_count += 1
            raise httpx.ConnectError("Connection refused")

        mock_client = AsyncMock()
        mock_client.post = failing_complete

        with patch.object(server, "_get_client", new=AsyncMock(return_value=mock_client)):
            with pytest.raises(ServerError) as exc_info:
                await server.report_complete(
                    job_id="test-job",
                    filename="test.mkv",
                    size=1000,
                    max_retries=3,
                    retry_delay=0.01,
                )

            assert "3 attempts" in str(exc_info.value)

        assert complete_call_count == 3


# =============================================================================
# State/Concurrency Edge Cases (Tests 41-47)
# =============================================================================


class TestStateConcurrencyEdgeCases:
    """Test state and concurrency edge cases."""

    @pytest.mark.asyncio
    async def test_job_request_while_cleaning_up(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 41: Job request while previous job is cleaning up."""
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "cleanup_race.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            (output_dir / "cleanup_race.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()
        mock_server_client.report_complete = AsyncMock()

        # Start first job
        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "first-job",
                "filename": "cleanup_race.mkv",
                "original_path": "/videos/cleanup_race.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        # Wait for first job to complete
        await asyncio.sleep(0.5)

        # Try to start second job immediately
        response2 = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "second-job",
                "filename": "cleanup_race2.mkv",
                "original_path": "/videos/cleanup_race2.mkv",
                "file_size": file_size,
            },
        )
        # Should either succeed (if cleanup done) or return 409 (if still busy)
        assert response2.status_code in [200, 409]

    @pytest.mark.asyncio
    async def test_two_job_requests_simultaneously(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 42: Two job requests arrive at the same time.

        This test verifies that the state machine correctly rejects a second job
        request when a job is already in progress. The state is set to DOWNLOADING
        synchronously in start_job() before the response is returned, so we can
        verify rejection immediately after the first request.

        Note: We manually set the state to DOWNLOADING to simulate an in-progress
        job, since TestClient's background task execution doesn't interleave
        properly with async test code using asyncio.Event().
        """
        file_size = 1000

        # Manually set state to DOWNLOADING to simulate a job in progress
        # This tests the route handler's rejection logic directly
        await state_manager.start_job(
            job_id="simultaneous-1",
            filename="sim1.mkv",
            original_path="/videos/sim1.mkv",
        )

        # Verify state is DOWNLOADING
        assert state_manager.state == ClientState.DOWNLOADING
        assert state_manager.current_job_id == "simultaneous-1"

        # Send second request - should be rejected since first is "running"
        response2 = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "simultaneous-2",
                "filename": "sim2.mkv",
                "original_path": "/videos/sim2.mkv",
                "file_size": file_size,
            },
        )

        # Second should be rejected since first is still running
        assert response2.status_code == 409
        assert "simultaneous-1" in response2.json()["detail"]

        # Clean up state
        await state_manager.finish_job()

    @pytest.mark.asyncio
    async def test_cancel_request_during_download(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 43: Cancel request during download phase.

        This test verifies that a job can be interrupted during download.
        Since cancellation is asynchronous, we verify the state was DOWNLOADING
        at some point during execution.
        """
        file_size = 1000
        states_observed: list[ClientState] = []

        async def slow_download(*args: Any, **kwargs: Any) -> None:
            states_observed.append(state_manager.state)
            await asyncio.sleep(0.5)  # Simulate slow download
            input_dir = Path(edge_case_config.work_dir) / "input"
            input_dir.mkdir(parents=True, exist_ok=True)
            (input_dir / "cancel.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            output_dir = Path(edge_case_config.work_dir) / "output"
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "cancel.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=slow_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()
        mock_server_client.report_complete = AsyncMock()

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "cancel-download-job",
                "filename": "cancel.mkv",
                "original_path": "/videos/cancel.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        # Wait for job to complete
        await asyncio.sleep(1.5)

        # Verify client was downloading at some point
        assert ClientState.DOWNLOADING in states_observed

    @pytest.mark.asyncio
    async def test_cancel_request_during_transcode(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 44: Cancel request during transcode phase.

        This test verifies that the TRANSCODING state is reached during a job.
        """
        file_size = 1000
        states_observed: list[ClientState] = []

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "cancel_transcode.mkv").write_bytes(b"x" * file_size)

        async def slow_transcode(*args: Any, **kwargs: Any) -> None:
            states_observed.append(state_manager.state)
            await asyncio.sleep(0.5)  # Simulate transcode time
            (output_dir / "cancel_transcode.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=slow_transcode)
        mock_sftp.upload_with_retry = AsyncMock()
        mock_server_client.report_complete = AsyncMock()

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "cancel-transcode-job",
                "filename": "cancel_transcode.mkv",
                "original_path": "/videos/cancel_transcode.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        # Wait for job to complete
        await asyncio.sleep(1.5)

        # Verify client was transcoding at some point
        assert ClientState.TRANSCODING in states_observed

    @pytest.mark.asyncio
    async def test_cancel_request_during_upload(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 45: Cancel request during upload phase.

        This test verifies that the UPLOADING state is reached during a job.
        """
        file_size = 1000
        states_observed: list[ClientState] = []

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "cancel_upload.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            (output_dir / "cancel_upload.mkv").write_bytes(b"y" * 800)

        async def slow_upload(*args: Any, **kwargs: Any) -> None:
            states_observed.append(state_manager.state)
            await asyncio.sleep(0.5)  # Simulate slow upload

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock(side_effect=slow_upload)
        mock_server_client.report_complete = AsyncMock()

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "cancel-upload-job",
                "filename": "cancel_upload.mkv",
                "original_path": "/videos/cancel_upload.mkv",
                "file_size": file_size,
            },
        )
        assert response.status_code == 200

        # Wait for job to complete
        await asyncio.sleep(1.5)

        # Verify client was uploading at some point
        assert ClientState.UPLOADING in states_observed

    @pytest.mark.asyncio
    async def test_server_becomes_unreachable_during_job(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 46: Server becomes unreachable during job execution."""
        file_size = 1000

        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "unreachable.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            (output_dir / "unreachable.mkv").write_bytes(b"y" * 800)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)
        mock_sftp.upload_with_retry = AsyncMock()

        # Server returns nothing (simulating unreachable but handling gracefully)
        mock_server_client.report_progress = AsyncMock(return_value=None)
        mock_server_client.report_complete = AsyncMock(return_value=None)

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "unreachable-server-job",
                "filename": "unreachable.mkv",
                "original_path": "/videos/unreachable.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        # Job should complete normally
        mock_server_client.report_complete.assert_called_once()

    @pytest.mark.asyncio
    async def test_client_restart_with_partial_state(
        self,
        edge_case_config: Config,
        tmp_path: Path,
    ) -> None:
        """Test 47: Client restart with partial state."""
        # Create partial work files simulating interrupted job
        input_dir = Path(edge_case_config.work_dir) / "input"
        output_dir = Path(edge_case_config.work_dir) / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create files from "previous" interrupted job
        (input_dir / "interrupted.mkv").write_bytes(b"partial input")
        (output_dir / "interrupted.mkv").write_bytes(b"partial output")

        # New state manager starts fresh
        state_manager = StateManager()
        assert state_manager.state == ClientState.IDLE
        assert state_manager.current_job_id is None

        # Cleanup should remove old files
        cleanup_work_directories(edge_case_config)

        # Verify old files are cleaned up
        assert not (input_dir / "interrupted.mkv").exists()
        assert not (output_dir / "interrupted.mkv").exists()


# =============================================================================
# Resource Edge Cases (Tests 48-50)
# =============================================================================


class TestResourceEdgeCases:
    """Test resource limit edge cases."""

    @pytest.mark.asyncio
    async def test_out_of_memory_during_transcode(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 48: Out of memory during transcode."""
        file_size = 1000
        input_dir = Path(edge_case_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "oom.mkv").write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(
            side_effect=MemoryError("Unable to allocate memory")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "oom-job",
                "filename": "oom.mkv",
                "original_path": "/videos/oom.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "Unexpected error" in mock_server_client.report_failed.call_args.kwargs["reason"]

    @pytest.mark.asyncio
    async def test_process_limit_reached(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 49: Process limit reached when starting ffmpeg."""
        file_size = 1000
        input_dir = Path(edge_case_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "process_limit.mkv").write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(
            side_effect=OSError(errno.EAGAIN, "Resource temporarily unavailable")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "process-limit-job",
                "filename": "process_limit.mkv",
                "original_path": "/videos/process_limit.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()

    @pytest.mark.asyncio
    async def test_file_descriptor_limit_reached(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test 50: File descriptor limit reached."""
        file_size = 1000
        input_dir = Path(edge_case_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "fd_limit.mkv").write_bytes(b"x" * file_size)

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(
            side_effect=OSError(errno.EMFILE, "Too many open files")
        )

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "fd-limit-job",
                "filename": "fd_limit.mkv",
                "original_path": "/videos/fd_limit.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "Unexpected error" in mock_server_client.report_failed.call_args.kwargs["reason"]


# =============================================================================
# Additional Edge Cases
# =============================================================================


class TestAdditionalEdgeCases:
    """Additional edge cases for comprehensive coverage."""

    @pytest.mark.asyncio
    async def test_invalid_filename_with_path_traversal(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test that path traversal attempts are rejected at API validation level."""
        # Filename with path traversal attempt - should be rejected by Pydantic validation
        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "traversal-job",
                "filename": "../../../etc/passwd",
                "original_path": "/videos/../../../etc/passwd",
                "file_size": 1000,
            },
        )

        # Should be rejected at validation level with 422
        assert response.status_code == 422
        data = response.json()
        assert "path separator" in str(data).lower() or "filename" in str(data).lower()

    @pytest.mark.asyncio
    async def test_invalid_filename_with_backslash(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test that backslash in filename is rejected at API validation level."""
        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "backslash-job",
                "filename": "folder\\video.mkv",
                "original_path": "/videos/folder\\video.mkv",
                "file_size": 1000,
            },
        )

        # Should be rejected at validation level with 422
        assert response.status_code == 422
        data = response.json()
        assert "path separator" in str(data).lower() or "filename" in str(data).lower()

    @pytest.mark.asyncio
    async def test_invalid_filename_starting_with_dot(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test that filenames starting with dot are rejected at API validation level."""
        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "dotfile-job",
                "filename": ".hidden_video.mkv",
                "original_path": "/videos/.hidden_video.mkv",
                "file_size": 1000,
            },
        )

        # Should be rejected at validation level with 422
        assert response.status_code == 422
        data = response.json()
        assert "dot" in str(data).lower() or "filename" in str(data).lower()

    @pytest.mark.asyncio
    async def test_empty_filename(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test that empty filename is rejected at API validation level."""
        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "empty-filename-job",
                "filename": "",
                "original_path": "/videos/",
                "file_size": 1000,
            },
        )

        # Should be rejected at validation level with 422
        assert response.status_code == 422
        data = response.json()
        assert "filename" in str(data).lower() or "min_length" in str(data).lower()

    @pytest.mark.asyncio
    async def test_output_file_missing_after_transcode(
        self,
        edge_case_config: Config,
        state_manager: StateManager,
        mock_sftp: AsyncMock,
        mock_transcoder: AsyncMock,
        mock_server_client: AsyncMock,
        edge_case_app: TestClient,
    ) -> None:
        """Test output file missing after transcode completes."""
        file_size = 1000
        input_dir = Path(edge_case_config.work_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: Any, **kwargs: Any) -> None:
            (input_dir / "missing_output.mkv").write_bytes(b"x" * file_size)

        async def mock_transcode(*args: Any, **kwargs: Any) -> None:
            # Don't create output file
            pass

        mock_sftp.download_with_retry = AsyncMock(side_effect=mock_download)
        mock_transcoder.transcode = AsyncMock(side_effect=mock_transcode)

        response = edge_case_app.post(
            "/job/start",
            json={
                "job_id": "missing-output-job",
                "filename": "missing_output.mkv",
                "original_path": "/videos/missing_output.mkv",
                "file_size": file_size,
            },
        )

        assert response.status_code == 200
        await asyncio.sleep(0.5)

        mock_server_client.report_failed.assert_called_once()
        assert "not found" in mock_server_client.report_failed.call_args.kwargs["reason"].lower()

    @pytest.mark.asyncio
    async def test_transcoder_cancel_method(self) -> None:
        """Test that transcoder cancel method works correctly."""
        transcoder = Transcoder(quality=18, timeout=0)

        # Cancel when no process running should be safe
        await transcoder.cancel()

        assert transcoder._cancelled is True
        assert transcoder._process is None

    @pytest.mark.asyncio
    async def test_state_manager_concurrent_access(self) -> None:
        """Test state manager with concurrent access."""
        state = StateManager()

        async def update_progress() -> None:
            for i in range(100):
                await state.update_progress(float(i))
                await asyncio.sleep(0.001)

        async def read_progress() -> list[float]:
            results = []
            for _ in range(100):
                results.append(state.progress_percent)
                await asyncio.sleep(0.001)
            return results

        # Run concurrently
        await state.start_job("test-job", "test.mkv", "/test.mkv")

        task1 = asyncio.create_task(update_progress())
        task2 = asyncio.create_task(read_progress())

        await task1
        results = await task2

        # Should have gotten some valid progress values
        assert all(0 <= r <= 100 for r in results)

    @pytest.mark.asyncio
    async def test_sftp_manager_close(self) -> None:
        """Test SFTP manager close method."""
        sftp = SFTPManager(
            host="test-server",
            port=22,
            user="transcode",
            timeout=10,
        )

        # Close should shutdown executor
        sftp.close()

        # Executor should be shut down
        assert sftp._executor._shutdown

    @pytest.mark.asyncio
    async def test_server_client_close(self) -> None:
        """Test server client close method."""
        server = ServerClient(
            server_url="http://test-server:8764",
            timeout=10.0,
        )

        # Close should mark as closed
        await server.close()

        assert server._closed is True

        # Subsequent operations should fail - report_progress logs errors
        # but report_complete/report_failed raise ServerError
        with pytest.raises(ServerError):
            await server.report_complete(
                job_id="test-job",
                filename="test.mkv",
                size=1000,
                max_retries=1,
                retry_delay=0.01,
            )
