"""Tests to cover remaining uncovered lines for 98%+ coverage."""

import asyncio
import contextlib
import json
from collections.abc import Awaitable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ============================================================================
# API Models Tests (lines 29, 31, 40)
# ============================================================================


class TestJobStartRequestValidation:
    """Tests for JobStartRequest validation edge cases."""

    def test_filename_with_forward_slash(self) -> None:
        """Test filename validation rejects forward slash."""
        from pydantic import ValidationError

        from transcode_client.api.models import JobStartRequest

        with pytest.raises(ValidationError) as exc_info:
            JobStartRequest(
                job_id="test-123",
                filename="path/to/file.mkv",
                original_path="/movies/movie.mkv",
                file_size=1000,
            )
        assert "path separators" in str(exc_info.value).lower()

    def test_filename_with_backslash(self) -> None:
        """Test filename validation rejects backslash."""
        from pydantic import ValidationError

        from transcode_client.api.models import JobStartRequest

        with pytest.raises(ValidationError) as exc_info:
            JobStartRequest(
                job_id="test-123",
                filename="path\\to\\file.mkv",
                original_path="/movies/movie.mkv",
                file_size=1000,
            )
        assert "path separators" in str(exc_info.value).lower()

    def test_filename_starting_with_dot(self) -> None:
        """Test filename validation rejects leading dot."""
        from pydantic import ValidationError

        from transcode_client.api.models import JobStartRequest

        with pytest.raises(ValidationError) as exc_info:
            JobStartRequest(
                job_id="test-123",
                filename=".hidden_file.mkv",
                original_path="/movies/movie.mkv",
                file_size=1000,
            )
        assert "dot" in str(exc_info.value).lower()

    def test_job_id_whitespace_only(self) -> None:
        """Test job_id validation rejects whitespace-only."""
        from pydantic import ValidationError

        from transcode_client.api.models import JobStartRequest

        with pytest.raises(ValidationError) as exc_info:
            JobStartRequest(
                job_id="   ",
                filename="movie.mkv",
                original_path="/movies/movie.mkv",
                file_size=1000,
            )
        assert "empty" in str(exc_info.value).lower() or "whitespace" in str(exc_info.value).lower()


# ============================================================================
# API Routes Tests (lines 51, 58, 65, 72, 79)
# ============================================================================


class TestRoutesDependencyNotInitialized:
    """Tests for dependency getter RuntimeErrors."""

    def test_get_state_not_initialized(self) -> None:
        """Test get_state raises RuntimeError when not initialized."""
        from transcode_client.api import routes

        # Save original state
        original_state = routes._state
        try:
            routes._state = None
            with pytest.raises(RuntimeError, match="State manager not initialized"):
                routes.get_state()
        finally:
            routes._state = original_state

    def test_get_config_not_initialized(self) -> None:
        """Test get_config raises RuntimeError when not initialized."""
        from transcode_client.api import routes

        original_config = routes._config
        try:
            routes._config = None
            with pytest.raises(RuntimeError, match="Config not initialized"):
                routes.get_config()
        finally:
            routes._config = original_config

    def test_get_sftp_not_initialized(self) -> None:
        """Test get_sftp raises RuntimeError when not initialized."""
        from transcode_client.api import routes

        original_sftp = routes._sftp
        try:
            routes._sftp = None
            with pytest.raises(RuntimeError, match="SFTP manager not initialized"):
                routes.get_sftp()
        finally:
            routes._sftp = original_sftp

    def test_get_transcoder_not_initialized(self) -> None:
        """Test get_transcoder raises RuntimeError when not initialized."""
        from transcode_client.api import routes

        original_transcoder = routes._transcoder
        try:
            routes._transcoder = None
            with pytest.raises(RuntimeError, match="Transcoder not initialized"):
                routes.get_transcoder()
        finally:
            routes._transcoder = original_transcoder

    def test_get_server_client_not_initialized(self) -> None:
        """Test get_server_client raises RuntimeError when not initialized."""
        from transcode_client.api import routes

        original_server_client = routes._server_client
        try:
            routes._server_client = None
            with pytest.raises(RuntimeError, match="Server client not initialized"):
                routes.get_server_client()
        finally:
            routes._server_client = original_server_client


# ============================================================================
# Config Tests (lines 85, 122, 159->158, 164-170)
# ============================================================================


class TestConfigWorkDirValidation:
    """Tests for work_dir validation edge cases."""

    def test_empty_work_dir_raises_error(self) -> None:
        """Test that empty work_dir raises ValueError."""
        from transcode_client.config import Config

        with pytest.raises(ValueError, match="cannot be empty"):
            Config(
                server_url="http://example.com",
                ssh_host="example.com",
                ssh_user="user",
                outbox_remote_path="/out",
                inbox_remote_path="/in",
                work_dir="",
            )


class TestLoadConfigEnvVar:
    """Tests for load_config with environment variables."""

    def test_load_config_from_env_var(self, tmp_path: Path) -> None:
        """Test loading config path from CONFIG_PATH env var."""
        from transcode_client.config import load_config

        config_data = {
            "server_url": "http://example-server:8764",
            "ssh_host": "example-server",
            "ssh_user": "transcode",
            "outbox_remote_path": "/data/outbox",
            "inbox_remote_path": "/data/inbox",
        }

        config_file = tmp_path / "test_config.json"
        with open(config_file, "w") as f:
            json.dump(config_data, f)

        with patch.dict("os.environ", {"CONFIG_PATH": str(config_file)}):
            config = load_config()  # No argument - uses env var

        assert config.server_url == "http://example-server:8764"


class TestCleanupWorkDirectoriesEdgeCases:
    """Tests for cleanup_work_directories edge cases."""

    def test_cleanup_nested_directory(self, tmp_path: Path) -> None:
        """Test cleanup handles nested directories."""
        from transcode_client.config import (
            Config,
            cleanup_work_directories,
            ensure_work_directories,
        )

        config = Config(
            server_url="http://example.com",
            ssh_host="example.com",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
        )

        input_dir, output_dir = ensure_work_directories(config)

        # Create nested directory
        nested_dir = input_dir / "nested" / "deep"
        nested_dir.mkdir(parents=True)
        (nested_dir / "file.txt").write_text("content")

        # Cleanup should remove nested directories
        cleanup_work_directories(config)

        assert not (input_dir / "nested").exists()

    def test_cleanup_nonexistent_directories(self, tmp_path: Path) -> None:
        """Test cleanup handles non-existent directories gracefully."""
        from transcode_client.config import Config, cleanup_work_directories

        config = Config(
            server_url="http://example.com",
            ssh_host="example.com",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "nonexistent_workdir"),
        )

        # Should not raise even if directories don't exist
        cleanup_work_directories(config)

    def test_cleanup_handles_oserror(self, tmp_path: Path) -> None:
        """Test cleanup handles OSError gracefully."""
        from transcode_client.config import (
            Config,
            cleanup_work_directories,
            ensure_work_directories,
        )

        config = Config(
            server_url="http://example.com",
            ssh_host="example.com",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
        )

        input_dir, _ = ensure_work_directories(config)
        test_file = input_dir / "test.txt"
        test_file.write_text("content")

        # Mock unlink to raise OSError
        with patch.object(Path, "unlink", side_effect=OSError("Permission denied")):
            # Should not raise
            cleanup_work_directories(config)


# ============================================================================
# Logging Config Tests (lines 68, 76, 84-86)
# ============================================================================


class TestLoggingConfigCleanup:
    """Tests for logging cleanup edge cases."""

    def test_cleanup_old_logs_nonexistent_dir(self, tmp_path: Path) -> None:
        """Test cleanup handles non-existent log directory."""
        from transcode_client.logging_config import LoggingConfig

        config = LoggingConfig(
            log_dir=tmp_path / "nonexistent_logs",
            log_level="INFO",
        )

        # Should not raise
        config._cleanup_old_logs()

    def test_cleanup_old_logs_removes_old_files(self, tmp_path: Path) -> None:
        """Test cleanup removes files older than retention period."""
        import os

        from transcode_client.logging_config import LoggingConfig

        config = LoggingConfig(
            log_dir=tmp_path,
            log_level="INFO",
            log_retention_days=1,
        )

        # Create an old log file
        old_log = tmp_path / "transcode-client.log.1"
        old_log.write_text("old log content")

        # Set modification time to 2 days ago
        old_time = (datetime.now() - timedelta(days=2)).timestamp()
        os.utime(old_log, (old_time, old_time))

        config._cleanup_old_logs()

        assert not old_log.exists()

    def test_cleanup_old_logs_keeps_recent_files(self, tmp_path: Path) -> None:
        """Test cleanup keeps recent files."""
        from transcode_client.logging_config import LoggingConfig

        config = LoggingConfig(
            log_dir=tmp_path,
            log_level="INFO",
            log_retention_days=3,
        )

        # Create a recent log file
        recent_log = tmp_path / "transcode-client.log"
        recent_log.write_text("recent log content")

        config._cleanup_old_logs()

        assert recent_log.exists()

    def test_cleanup_old_logs_handles_file_deleted_during_iteration(self, tmp_path: Path) -> None:
        """Test cleanup handles file deleted during iteration."""
        from transcode_client.logging_config import LoggingConfig

        config = LoggingConfig(
            log_dir=tmp_path,
            log_level="INFO",
        )

        log_file = tmp_path / "transcode-client.log.old"
        log_file.write_text("content")

        # Mock exists to return False (file deleted during iteration)
        original_exists = Path.exists

        def mock_exists(self: Path) -> bool:
            if "old" in str(self):
                return False
            return original_exists(self)

        with patch.object(Path, "exists", mock_exists):
            # Should not raise
            config._cleanup_old_logs()

    def test_cleanup_old_logs_handles_oserror(self, tmp_path: Path) -> None:
        """Test cleanup handles OSError during file operations."""
        import os

        from transcode_client.logging_config import LoggingConfig

        config = LoggingConfig(
            log_dir=tmp_path,
            log_level="INFO",
            log_retention_days=1,
        )

        old_log = tmp_path / "transcode-client.log.old"
        old_log.write_text("content")
        old_time = (datetime.now() - timedelta(days=2)).timestamp()
        os.utime(old_log, (old_time, old_time))

        # Mock unlink to raise OSError
        with patch.object(Path, "unlink", side_effect=OSError("Permission denied")):
            # Should not raise
            config._cleanup_old_logs()


# ============================================================================
# Probe Tests (lines 59, 64, 66)
# ============================================================================


class TestProbeEdgeCases:
    """Tests for probe module edge cases."""

    @pytest.mark.asyncio
    async def test_get_duration_missing_duration_field(self, tmp_path: Path) -> None:
        """Test get_duration raises when duration not in output."""
        from transcode_client.probe import ProbeError, get_duration

        test_file = tmp_path / "test.mkv"
        test_file.write_bytes(b"fake video content")

        # Mock ffprobe to return output without duration
        async def mock_communicate() -> tuple[bytes, bytes]:
            return b'{"format": {}}', b""

        mock_process = MagicMock()
        mock_process.returncode = 0
        mock_process.communicate = mock_communicate

        with patch("asyncio.create_subprocess_exec", return_value=mock_process):
            with pytest.raises(ProbeError, match="Duration not found"):
                await get_duration(test_file)

    @pytest.mark.asyncio
    async def test_get_duration_invalid_json(self, tmp_path: Path) -> None:
        """Test get_duration raises on invalid JSON."""
        from transcode_client.probe import ProbeError, get_duration

        test_file = tmp_path / "test.mkv"
        test_file.write_bytes(b"fake video content")

        async def mock_communicate() -> tuple[bytes, bytes]:
            return b"not valid json", b""

        mock_process = MagicMock()
        mock_process.returncode = 0
        mock_process.communicate = mock_communicate

        with patch("asyncio.create_subprocess_exec", return_value=mock_process):
            with pytest.raises(ProbeError, match="Failed to parse"):
                await get_duration(test_file)

    @pytest.mark.asyncio
    async def test_get_duration_ffprobe_not_found(self, tmp_path: Path) -> None:
        """Test get_duration raises when ffprobe not found."""
        from transcode_client.probe import ProbeError, get_duration

        test_file = tmp_path / "test.mkv"
        test_file.write_bytes(b"fake video content")

        with patch("asyncio.create_subprocess_exec", side_effect=FileNotFoundError()):
            with pytest.raises(ProbeError, match="ffprobe not found"):
                await get_duration(test_file)


# ============================================================================
# Server Client Tests (lines 57, 58->60)
# ============================================================================


class TestServerClientClosed:
    """Tests for ServerClient closed state."""

    @pytest.mark.asyncio
    async def test_get_client_when_closed_raises_error(self) -> None:
        """Test _get_client raises ServerError when closed."""
        from transcode_client.server import ServerClient, ServerError

        client = ServerClient("http://localhost:8764")
        await client.close()

        with pytest.raises(ServerError, match="Client has been closed"):
            await client._get_client()


# ============================================================================
# SFTP Tests (lines 125->128, 160-162, 194->197, 215-216, 224-225, 270-271)
# ============================================================================


class TestSFTPEdgeCases:
    """Tests for SFTP edge cases."""

    def test_download_sync_no_channel(self, tmp_path: Path) -> None:
        """Test download handles None channel gracefully."""
        from transcode_client.sftp import SFTPManager

        manager = SFTPManager("host", 22, "user", timeout=10)

        with patch.object(manager, "_create_client") as mock_create:
            mock_client = MagicMock()
            mock_create.return_value = mock_client

            mock_sftp = MagicMock()
            mock_sftp.get_channel.return_value = None  # No channel
            mock_sftp.stat.return_value = MagicMock(st_size=100)
            mock_client.open_sftp.return_value = mock_sftp

            with patch.object(manager, "_connect"):
                manager._download_sync("/remote/file", tmp_path / "local_file")

            mock_sftp.get.assert_called_once()

    def test_download_sync_timeout_in_outer_block(self, tmp_path: Path) -> None:
        """Test download handles TimeoutError in outer try block."""
        from transcode_client.sftp import SFTPManager, SFTPTimeoutError

        manager = SFTPManager("host", 22, "user", timeout=10)

        with patch.object(manager, "_create_client") as mock_create:
            mock_client = MagicMock()
            mock_create.return_value = mock_client

            # open_sftp raises TimeoutError
            mock_client.open_sftp.side_effect = TimeoutError("Connection timeout")

            with patch.object(manager, "_connect"):
                with pytest.raises(SFTPTimeoutError, match="Download timed out"):
                    manager._download_sync("/remote/file", tmp_path / "local_file")

    def test_download_sync_oserror_in_outer_block(self, tmp_path: Path) -> None:
        """Test download handles OSError in outer try block."""
        from transcode_client.sftp import SFTPError, SFTPManager

        manager = SFTPManager("host", 22, "user", timeout=10)

        with patch.object(manager, "_create_client") as mock_create:
            mock_client = MagicMock()
            mock_create.return_value = mock_client

            # open_sftp raises OSError
            mock_client.open_sftp.side_effect = OSError("Network error")

            with patch.object(manager, "_connect"):
                with pytest.raises(SFTPError, match="SFTP operation failed"):
                    manager._download_sync("/remote/file", tmp_path / "local_file")

    def test_upload_sync_no_channel(self, tmp_path: Path) -> None:
        """Test upload handles None channel gracefully."""
        from transcode_client.sftp import SFTPManager

        manager = SFTPManager("host", 22, "user", timeout=10)

        local_file = tmp_path / "local_file"
        local_file.write_bytes(b"content")

        with patch.object(manager, "_create_client") as mock_create:
            mock_client = MagicMock()
            mock_create.return_value = mock_client

            mock_sftp = MagicMock()
            mock_sftp.get_channel.return_value = None  # No channel
            mock_client.open_sftp.return_value = mock_sftp

            with patch.object(manager, "_connect"):
                manager._upload_sync(local_file, "/remote/file")

            mock_sftp.put.assert_called_once()

    def test_upload_sync_oserror_in_put(self, tmp_path: Path) -> None:
        """Test upload handles OSError during put."""
        from transcode_client.sftp import SFTPError, SFTPManager

        manager = SFTPManager("host", 22, "user", timeout=10)

        local_file = tmp_path / "local_file"
        local_file.write_bytes(b"content")

        with patch.object(manager, "_create_client") as mock_create:
            mock_client = MagicMock()
            mock_create.return_value = mock_client

            mock_sftp = MagicMock()
            mock_sftp.get_channel.return_value = MagicMock()
            mock_sftp.put.side_effect = OSError("Disk full")
            mock_client.open_sftp.return_value = mock_sftp

            with patch.object(manager, "_connect"):
                with pytest.raises(SFTPError, match="SFTP upload operation failed"):
                    manager._upload_sync(local_file, "/remote/file")

    def test_upload_sync_timeout_in_outer_block(self, tmp_path: Path) -> None:
        """Test upload handles TimeoutError in outer try block."""
        from transcode_client.sftp import SFTPManager, SFTPTimeoutError

        manager = SFTPManager("host", 22, "user", timeout=10)

        local_file = tmp_path / "local_file"
        local_file.write_bytes(b"content")

        with patch.object(manager, "_create_client") as mock_create:
            mock_client = MagicMock()
            mock_create.return_value = mock_client

            mock_client.open_sftp.side_effect = TimeoutError("Connection timeout")

            with patch.object(manager, "_connect"):
                with pytest.raises(SFTPTimeoutError, match="Upload timed out"):
                    manager._upload_sync(local_file, "/remote/file")

    def test_upload_sync_oserror_in_outer_block(self, tmp_path: Path) -> None:
        """Test upload handles OSError in outer try block."""
        from transcode_client.sftp import SFTPError, SFTPManager

        manager = SFTPManager("host", 22, "user", timeout=10)

        local_file = tmp_path / "local_file"
        local_file.write_bytes(b"content")

        with patch.object(manager, "_create_client") as mock_create:
            mock_client = MagicMock()
            mock_create.return_value = mock_client

            mock_client.open_sftp.side_effect = OSError("Network error")

            with patch.object(manager, "_connect"):
                with pytest.raises(SFTPError, match="SFTP operation failed"):
                    manager._upload_sync(local_file, "/remote/file")


# ============================================================================
# State Manager Tests (lines 44-46, 55-56, 64, 71-74, 83, etc.)
# ============================================================================


class TestStateManagerProperties:
    """Tests for StateManager property accessors."""

    def test_state_property(self) -> None:
        """Test state property returns current state."""
        from transcode_client.state import ClientState, StateManager

        manager = StateManager()
        assert manager.state == ClientState.IDLE

    def test_current_job_id_property(self) -> None:
        """Test current_job_id property returns None initially."""
        from transcode_client.state import StateManager

        manager = StateManager()
        assert manager.current_job_id is None

    def test_current_filename_property(self) -> None:
        """Test current_filename property returns None initially."""
        from transcode_client.state import StateManager

        manager = StateManager()
        assert manager.current_filename is None

    def test_current_original_path_property(self) -> None:
        """Test current_original_path property returns None initially."""
        from transcode_client.state import StateManager

        manager = StateManager()
        assert manager.current_original_path is None

    def test_progress_percent_property(self) -> None:
        """Test progress_percent property returns 0 initially."""
        from transcode_client.state import StateManager

        manager = StateManager()
        assert manager.progress_percent == 0.0

    @pytest.mark.asyncio
    async def test_current_original_path_after_start_job(self) -> None:
        """Test current_original_path is set after starting job."""
        from transcode_client.state import StateManager

        manager = StateManager()
        await manager.start_job("job-1", "file.mkv", "/path/to/file.mkv")
        assert manager.current_original_path == "/path/to/file.mkv"


# ============================================================================
# Transcode Tests (lines 97-98, 179, 253-254)
# ============================================================================


class TestTranscoderCancelEdgeCases:
    """Tests for Transcoder cancel edge cases."""

    @pytest.mark.asyncio
    async def test_cancel_wait_timeout_kills_process(self) -> None:
        """Test cancel kills process if terminate doesn't work within timeout."""
        from transcode_client.transcode import Transcoder

        transcoder = Transcoder()

        mock_process = MagicMock()
        mock_process.terminate = MagicMock()
        mock_process.kill = MagicMock()

        # wait() times out
        async def slow_wait() -> None:
            await asyncio.sleep(10)

        mock_process.wait = slow_wait

        transcoder._process = mock_process

        # Should complete quickly due to wait_for timeout
        await asyncio.wait_for(transcoder.cancel(), timeout=10.0)

        mock_process.terminate.assert_called_once()
        mock_process.kill.assert_called_once()


class TestTranscoderTerminateProcessEdgeCases:
    """Tests for _terminate_process edge cases."""

    @pytest.mark.asyncio
    async def test_terminate_process_wait_timeout_kills(self) -> None:
        """Test _terminate_process kills if wait times out."""
        from transcode_client.transcode import Transcoder

        transcoder = Transcoder()

        mock_process = MagicMock()
        mock_process.terminate = MagicMock()
        mock_process.kill = MagicMock()

        async def slow_wait() -> None:
            await asyncio.sleep(10)

        mock_process.wait = slow_wait

        transcoder._process = mock_process

        await asyncio.wait_for(transcoder._terminate_process(), timeout=10.0)

        mock_process.terminate.assert_called_once()
        mock_process.kill.assert_called_once()

    @pytest.mark.asyncio
    async def test_terminate_process_lookup_error(self) -> None:
        """Test _terminate_process handles ProcessLookupError."""
        from transcode_client.transcode import Transcoder

        transcoder = Transcoder()

        mock_process = MagicMock()
        mock_process.terminate.side_effect = ProcessLookupError()

        transcoder._process = mock_process

        # Should not raise
        await transcoder._terminate_process()


class TestTranscoderCleanupPartialFile:
    """Tests for _cleanup_partial_file."""

    def test_cleanup_partial_file_success(self, tmp_path: Path) -> None:
        """Test cleanup removes partial file."""
        from transcode_client.transcode import Transcoder

        transcoder = Transcoder()
        partial_file = tmp_path / "partial.mkv"
        partial_file.write_bytes(b"partial content")

        transcoder._cleanup_partial_file(partial_file)

        assert not partial_file.exists()

    def test_cleanup_partial_file_not_exists(self, tmp_path: Path) -> None:
        """Test cleanup handles non-existent file."""
        from transcode_client.transcode import Transcoder

        transcoder = Transcoder()
        nonexistent = tmp_path / "nonexistent.mkv"

        # Should not raise
        transcoder._cleanup_partial_file(nonexistent)

    def test_cleanup_partial_file_exception(self, tmp_path: Path) -> None:
        """Test cleanup handles exception during unlink."""
        from transcode_client.transcode import Transcoder

        transcoder = Transcoder()
        partial_file = tmp_path / "partial.mkv"
        partial_file.write_bytes(b"content")

        with patch.object(Path, "unlink", side_effect=PermissionError("Permission denied")):
            # Should not raise
            transcoder._cleanup_partial_file(partial_file)


class TestTranscoderEmptyLineSkip:
    """Test that empty lines are skipped during progress parsing."""

    @pytest.mark.asyncio
    async def test_transcode_skips_empty_lines(self, tmp_path: Path) -> None:
        """Test transcode handles empty lines in ffmpeg output."""
        from transcode_client.transcode import Transcoder

        transcoder = Transcoder(quality=18)

        input_file = tmp_path / "input.mkv"
        input_file.write_bytes(b"fake video")
        output_file = tmp_path / "output.mkv"

        # Mock get_duration and get_audio_codecs
        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=10.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
        ):
            # Create mock process that outputs empty lines
            mock_process = MagicMock()
            mock_process.returncode = 0

            # Stdout with empty lines
            lines = [
                b"",
                b"out_time_ms=5000000",
                b"",
                b"progress=continue",
                b"",
            ]
            line_iter = iter(lines)

            async def readline() -> bytes:
                try:
                    return next(line_iter)
                except StopIteration:
                    return b""

            mock_stdout = MagicMock()
            mock_stdout.readline = readline

            mock_stderr = MagicMock()

            async def read_stderr() -> bytes:
                return b""

            mock_stderr.read = read_stderr

            mock_process.stdout = mock_stdout
            mock_process.stderr = mock_stderr

            async def wait() -> None:
                pass

            mock_process.wait = wait

            with patch("asyncio.create_subprocess_exec", return_value=mock_process):
                # Create output file to pass verification
                output_file.write_bytes(b"output content")

                progress_values: list[float] = []

                async def on_progress(percent: float) -> None:
                    progress_values.append(percent)

                await transcoder.transcode(input_file, output_file, on_progress)


# ============================================================================
# Job Worker Tests (lines 64, 84-89, 152, 171-176, 222-223)
# ============================================================================


class TestJobWorkerValidation:
    """Tests for job worker validation."""

    @pytest.mark.asyncio
    async def test_execute_job_invalid_filename_empty(self, tmp_path: Path) -> None:
        """Test execute_job rejects empty filename."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import ClientState, StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
        )

        state = StateManager()
        await state.start_job("test-job", "", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        transcoder = AsyncMock(spec=Transcoder)
        server = AsyncMock(spec=ServerClient)

        await execute_job(
            job_id="test-job",
            filename="",  # Empty filename
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )

        server.report_failed.assert_called_once()
        assert "Invalid filename" in server.report_failed.call_args[1]["reason"]
        assert state.state == ClientState.IDLE

    @pytest.mark.asyncio
    async def test_execute_job_invalid_filename_with_slash(self, tmp_path: Path) -> None:
        """Test execute_job rejects filename with slash."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
        )

        state = StateManager()
        await state.start_job("test-job", "path/file.mkv", "/path")

        server = AsyncMock(spec=ServerClient)

        await execute_job(
            job_id="test-job",
            filename="path/file.mkv",
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=AsyncMock(spec=SFTPManager),
            transcoder=AsyncMock(spec=Transcoder),
            server=server,
        )

        server.report_failed.assert_called_once()
        assert "Invalid filename" in server.report_failed.call_args[1]["reason"]

    @pytest.mark.asyncio
    async def test_execute_job_invalid_filename_dot_prefix(self, tmp_path: Path) -> None:
        """Test execute_job rejects filename starting with dot."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
        )

        state = StateManager()
        await state.start_job("test-job", ".hidden", "/path")

        server = AsyncMock(spec=ServerClient)

        await execute_job(
            job_id="test-job",
            filename=".hidden",
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=AsyncMock(spec=SFTPManager),
            transcoder=AsyncMock(spec=Transcoder),
            server=server,
        )

        server.report_failed.assert_called_once()


class TestJobWorkerProgressLogging:
    """Tests for download/upload progress logging."""

    @pytest.mark.asyncio
    async def test_download_progress_logging(self, tmp_path: Path) -> None:
        """Test download progress logging at milestones."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
            progress_report_interval_seconds=60,
        )

        state = StateManager()
        await state.start_job("test-job", "test.mkv", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        transcoder = AsyncMock(spec=Transcoder)
        server = AsyncMock(spec=ServerClient)

        input_path = config.input_dir / "test.mkv"
        output_path = config.output_dir / "test.mkv"

        config.input_dir.mkdir(parents=True, exist_ok=True)
        config.output_dir.mkdir(parents=True, exist_ok=True)

        # Mock download to call progress callback
        async def mock_download(
            remote_path: str,
            local_path: Path,
            max_retries: int,
            progress_callback: Any = None,
        ) -> None:
            if progress_callback:
                # Call at various percentages to trigger milestone logging
                progress_callback(250, 1000)  # 25%
                progress_callback(500, 1000)  # 50%
                progress_callback(750, 1000)  # 75%
                progress_callback(1000, 1000)  # 100%
            local_path.write_bytes(b"x" * 1000)

        sftp.download_with_retry = mock_download

        async def mock_transcode(*args: object, **kwargs: object) -> None:
            output_path.write_bytes(b"y" * 800)

        transcoder.transcode = mock_transcode

        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )

    @pytest.mark.asyncio
    async def test_upload_progress_logging(self, tmp_path: Path) -> None:
        """Test upload progress logging at milestones."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
            progress_report_interval_seconds=60,
        )

        state = StateManager()
        await state.start_job("test-job", "test.mkv", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        transcoder = AsyncMock(spec=Transcoder)
        server = AsyncMock(spec=ServerClient)

        input_path = config.input_dir / "test.mkv"
        output_path = config.output_dir / "test.mkv"

        config.input_dir.mkdir(parents=True, exist_ok=True)
        config.output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: object, **kwargs: object) -> None:
            input_path.write_bytes(b"x" * 1000)

        sftp.download_with_retry = mock_download

        async def mock_transcode(*args: object, **kwargs: object) -> None:
            output_path.write_bytes(b"y" * 800)

        transcoder.transcode = mock_transcode

        # Mock upload to call progress callback
        async def mock_upload(
            local_path: Path,
            remote_path: str,
            max_retries: int,
            progress_callback: Any = None,
        ) -> None:
            if progress_callback:
                progress_callback(200, 800)  # 25%
                progress_callback(400, 800)  # 50%
                progress_callback(600, 800)  # 75%
                progress_callback(800, 800)  # 100%

        sftp.upload_with_retry = mock_upload

        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )


class TestJobWorkerOutputVerification:
    """Tests for output file verification."""

    @pytest.mark.asyncio
    async def test_execute_job_output_not_found(self, tmp_path: Path) -> None:
        """Test execute_job fails when output file not found."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
            progress_report_interval_seconds=60,
        )

        state = StateManager()
        await state.start_job("test-job", "test.mkv", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        transcoder = AsyncMock(spec=Transcoder)
        server = AsyncMock(spec=ServerClient)

        config.input_dir.mkdir(parents=True, exist_ok=True)
        config.output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: object, **kwargs: object) -> None:
            (config.input_dir / "test.mkv").write_bytes(b"x" * 1000)

        sftp.download_with_retry = mock_download

        # Transcoder doesn't create output file
        async def mock_transcode(*args: object, **kwargs: object) -> None:
            pass  # Doesn't create output file

        transcoder.transcode = mock_transcode

        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )

        server.report_failed.assert_called_once()
        assert "Output file not found" in server.report_failed.call_args[1]["reason"]

    @pytest.mark.asyncio
    async def test_execute_job_output_empty(self, tmp_path: Path) -> None:
        """Test execute_job fails when output file is empty."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
            progress_report_interval_seconds=60,
        )

        state = StateManager()
        await state.start_job("test-job", "test.mkv", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        transcoder = AsyncMock(spec=Transcoder)
        server = AsyncMock(spec=ServerClient)

        config.input_dir.mkdir(parents=True, exist_ok=True)
        config.output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: object, **kwargs: object) -> None:
            (config.input_dir / "test.mkv").write_bytes(b"x" * 1000)

        sftp.download_with_retry = mock_download

        # Transcoder creates empty output file
        async def mock_transcode(*args: object, **kwargs: object) -> None:
            (config.output_dir / "test.mkv").write_bytes(b"")  # Empty file

        transcoder.transcode = mock_transcode

        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )

        server.report_failed.assert_called_once()
        assert "empty" in server.report_failed.call_args[1]["reason"].lower()


class TestJobWorkerCleanupFailure:
    """Tests for work directory cleanup failure handling."""

    @pytest.mark.asyncio
    async def test_cleanup_failure_logged(self, tmp_path: Path) -> None:
        """Test cleanup failure is logged but doesn't fail job."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import ClientState, StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
            progress_report_interval_seconds=60,
        )

        state = StateManager()
        await state.start_job("test-job", "test.mkv", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        transcoder = AsyncMock(spec=Transcoder)
        server = AsyncMock(spec=ServerClient)

        config.input_dir.mkdir(parents=True, exist_ok=True)
        config.output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: object, **kwargs: object) -> None:
            (config.input_dir / "test.mkv").write_bytes(b"x" * 1000)

        sftp.download_with_retry = mock_download

        async def mock_transcode(*args: object, **kwargs: object) -> None:
            (config.output_dir / "test.mkv").write_bytes(b"y" * 800)

        transcoder.transcode = mock_transcode

        # Mock cleanup to raise exception
        with patch(
            "transcode_client.workers.job_worker.cleanup_work_directories",
            side_effect=Exception("Cleanup failed"),
        ):
            await execute_job(
                job_id="test-job",
                filename="test.mkv",
                original_path="/path",
                file_size=1000,
                config=config,
                state=state,
                sftp=sftp,
                transcoder=transcoder,
                server=server,
            )

        # Job should still complete and return to idle
        assert state.state == ClientState.IDLE
        server.report_complete.assert_called_once()


class TestJobWorkerUnexpectedError:
    """Tests for unexpected error handling."""

    @pytest.mark.asyncio
    async def test_unexpected_error_reported(self, tmp_path: Path) -> None:
        """Test unexpected errors are reported to server."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import ClientState, StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
            progress_report_interval_seconds=60,
        )

        state = StateManager()
        await state.start_job("test-job", "test.mkv", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        transcoder = AsyncMock(spec=Transcoder)
        server = AsyncMock(spec=ServerClient)

        # Mock ensure_work_directories to raise unexpected error
        with patch(
            "transcode_client.workers.job_worker.ensure_work_directories",
            side_effect=RuntimeError("Unexpected!"),
        ):
            await execute_job(
                job_id="test-job",
                filename="test.mkv",
                original_path="/path",
                file_size=1000,
                config=config,
                state=state,
                sftp=sftp,
                transcoder=transcoder,
                server=server,
            )

        server.report_failed.assert_called_once()
        assert "Unexpected error" in server.report_failed.call_args[1]["reason"]
        assert state.state == ClientState.IDLE


class TestJobWorkerTranscodeTimeout:
    """Tests for transcode timeout handling."""

    @pytest.mark.asyncio
    async def test_transcode_timeout_error(self, tmp_path: Path) -> None:
        """Test transcode timeout is handled properly."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import Transcoder, TranscodeTimeoutError
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
            progress_report_interval_seconds=60,
        )

        state = StateManager()
        await state.start_job("test-job", "test.mkv", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        transcoder = AsyncMock(spec=Transcoder)
        server = AsyncMock(spec=ServerClient)

        config.input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: object, **kwargs: object) -> None:
            (config.input_dir / "test.mkv").write_bytes(b"x" * 1000)

        sftp.download_with_retry = mock_download
        transcoder.transcode.side_effect = TranscodeTimeoutError("No progress")

        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )

        server.report_failed.assert_called_once()
        assert "timed out" in server.report_failed.call_args[1]["reason"].lower()


class TestJobWorkerTranscodeCancelled:
    """Tests for transcode cancellation handling."""

    @pytest.mark.asyncio
    async def test_transcode_cancelled_error(self, tmp_path: Path) -> None:
        """Test transcode cancellation is handled properly."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import TranscodeCancelledError, Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
            progress_report_interval_seconds=60,
        )

        state = StateManager()
        await state.start_job("test-job", "test.mkv", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        transcoder = AsyncMock(spec=Transcoder)
        server = AsyncMock(spec=ServerClient)

        config.input_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: object, **kwargs: object) -> None:
            (config.input_dir / "test.mkv").write_bytes(b"x" * 1000)

        sftp.download_with_retry = mock_download
        transcoder.transcode.side_effect = TranscodeCancelledError("Cancelled")

        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )

        server.report_failed.assert_called_once()
        assert "cancelled" in server.report_failed.call_args[1]["reason"].lower()


class TestJobWorkerUploadFailure:
    """Tests for upload failure handling."""

    @pytest.mark.asyncio
    async def test_upload_failure(self, tmp_path: Path) -> None:
        """Test upload failure is reported properly."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPError, SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
            progress_report_interval_seconds=60,
        )

        state = StateManager()
        await state.start_job("test-job", "test.mkv", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        transcoder = AsyncMock(spec=Transcoder)
        server = AsyncMock(spec=ServerClient)

        config.input_dir.mkdir(parents=True, exist_ok=True)
        config.output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: object, **kwargs: object) -> None:
            (config.input_dir / "test.mkv").write_bytes(b"x" * 1000)

        sftp.download_with_retry = mock_download

        async def mock_transcode(*args: object, **kwargs: object) -> None:
            (config.output_dir / "test.mkv").write_bytes(b"y" * 800)

        transcoder.transcode = mock_transcode

        sftp.upload_with_retry.side_effect = SFTPError("Upload failed")

        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )

        server.report_failed.assert_called_once()
        assert "Upload failed" in server.report_failed.call_args[1]["reason"]


# ============================================================================
# Progress Reporter Tests
# ============================================================================


class TestProgressReporterNotTranscoding:
    """Tests for progress reporter when not in transcoding state."""

    @pytest.mark.asyncio
    async def test_progress_reporter_not_transcoding_state(self) -> None:
        """Test progress reporter doesn't report when not transcoding."""
        from transcode_client.server import ServerClient
        from transcode_client.state import StateManager
        from transcode_client.workers.job_worker import progress_reporter

        state = StateManager()
        server = AsyncMock(spec=ServerClient)

        # Start job but stay in downloading state
        await state.start_job("test-job", "test.mkv", "/path")
        # State is DOWNLOADING, not TRANSCODING

        task = asyncio.create_task(
            progress_reporter("test-job", state, server, interval=0.05)
        )

        await asyncio.sleep(0.1)

        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

        # Should not have reported progress since state is not TRANSCODING
        server.report_progress.assert_not_called()


# ============================================================================
# Additional Coverage Tests
# ============================================================================


class TestSFTPSystemHostKeys:
    """Tests for SFTP system host key loading."""

    def test_create_client_handles_system_host_keys_exception(self) -> None:
        """Test _create_client handles exception when loading system host keys."""
        from transcode_client.sftp import SFTPManager

        manager = SFTPManager("host", 22, "user")

        with patch("paramiko.SSHClient") as mock_ssh_class:
            mock_client = MagicMock()
            mock_ssh_class.return_value = mock_client
            # Make load_system_host_keys raise an exception
            mock_client.load_system_host_keys.side_effect = Exception("No host keys")

            client = manager._create_client()

            # Should have called load_system_host_keys but ignored the error
            mock_client.load_system_host_keys.assert_called_once()
            # Should still set the missing host key policy
            mock_client.set_missing_host_key_policy.assert_called_once()


class TestSFTPExecutorClose:
    """Tests for SFTP executor close method."""

    def test_close_handles_exception_during_shutdown(self) -> None:
        """Test close handles exception during executor shutdown."""
        from transcode_client.sftp import SFTPManager

        manager = SFTPManager("host", 22, "user")

        # Replace executor with a mock that raises on shutdown
        mock_executor = MagicMock()
        mock_executor.shutdown.side_effect = Exception("Already shut down")
        manager._executor = mock_executor

        # Should not raise
        manager.close()


class TestJobWorkerNullByte:
    """Tests for null byte in filename validation."""

    @pytest.mark.asyncio
    async def test_execute_job_null_byte_in_filename(self, tmp_path: Path) -> None:
        """Test execute_job rejects filename with null byte."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
        )

        state = StateManager()
        await state.start_job("test-job", "file\x00.mkv", "/path")

        server = AsyncMock(spec=ServerClient)

        await execute_job(
            job_id="test-job",
            filename="file\x00.mkv",  # Null byte in filename
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=AsyncMock(spec=SFTPManager),
            transcoder=AsyncMock(spec=Transcoder),
            server=server,
        )

        server.report_failed.assert_called_once()
        assert "null byte" in server.report_failed.call_args[1]["reason"].lower()


class TestJobWorkerDownloadProgressZeroTotal:
    """Tests for download progress with zero total."""

    @pytest.mark.asyncio
    async def test_download_progress_zero_total(self, tmp_path: Path) -> None:
        """Test download progress callback handles zero total bytes."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
            progress_report_interval_seconds=60,
        )

        state = StateManager()
        await state.start_job("test-job", "test.mkv", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        transcoder = AsyncMock(spec=Transcoder)
        server = AsyncMock(spec=ServerClient)

        input_path = config.input_dir / "test.mkv"
        output_path = config.output_dir / "test.mkv"

        config.input_dir.mkdir(parents=True, exist_ok=True)
        config.output_dir.mkdir(parents=True, exist_ok=True)

        # Mock download to call progress callback with zero total
        async def mock_download(
            remote_path: str,
            local_path: Path,
            max_retries: int,
            progress_callback: Any = None,
        ) -> None:
            if progress_callback:
                # Call with zero total to test the if total > 0 branch
                progress_callback(500, 0)
            local_path.write_bytes(b"x" * 1000)

        sftp.download_with_retry = mock_download

        async def mock_transcode(*args: object, **kwargs: object) -> None:
            output_path.write_bytes(b"y" * 800)

        transcoder.transcode = mock_transcode

        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )


class TestJobWorkerUploadProgressZeroTotal:
    """Tests for upload progress with zero total."""

    @pytest.mark.asyncio
    async def test_upload_progress_zero_total(self, tmp_path: Path) -> None:
        """Test upload progress callback handles zero total bytes."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
            progress_report_interval_seconds=60,
        )

        state = StateManager()
        await state.start_job("test-job", "test.mkv", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        transcoder = AsyncMock(spec=Transcoder)
        server = AsyncMock(spec=ServerClient)

        input_path = config.input_dir / "test.mkv"
        output_path = config.output_dir / "test.mkv"

        config.input_dir.mkdir(parents=True, exist_ok=True)
        config.output_dir.mkdir(parents=True, exist_ok=True)

        async def mock_download(*args: object, **kwargs: object) -> None:
            input_path.write_bytes(b"x" * 1000)

        sftp.download_with_retry = mock_download

        async def mock_transcode(*args: object, **kwargs: object) -> None:
            output_path.write_bytes(b"y" * 800)

        transcoder.transcode = mock_transcode

        # Mock upload to call progress callback with zero total
        async def mock_upload(
            local_path: Path,
            remote_path: str,
            max_retries: int,
            progress_callback: Any = None,
        ) -> None:
            if progress_callback:
                # Call with zero total to test the if total > 0 branch
                progress_callback(400, 0)

        sftp.upload_with_retry = mock_upload

        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=transcoder,
            server=server,
        )


class TestJobWorkerSizeMismatchCleanup:
    """Tests for cleanup on file size mismatch."""

    @pytest.mark.asyncio
    async def test_size_mismatch_cleanup_fails(self, tmp_path: Path) -> None:
        """Test that file size mismatch cleanup handles OSError."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
        )

        state = StateManager()
        await state.start_job("test-job", "test.mkv", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        server = AsyncMock(spec=ServerClient)

        config.input_dir.mkdir(parents=True, exist_ok=True)

        # Mock download to create a file with wrong size
        async def mock_download(*args: object, **kwargs: object) -> None:
            (config.input_dir / "test.mkv").write_bytes(b"x" * 500)

        sftp.download_with_retry = mock_download

        # Mock unlink to raise OSError
        original_unlink = Path.unlink

        def mock_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
            if "test.mkv" in str(self):
                raise OSError("Permission denied")
            return original_unlink(self, *args, **kwargs)

        with patch.object(Path, "unlink", mock_unlink):
            await execute_job(
                job_id="test-job",
                filename="test.mkv",
                original_path="/path",
                file_size=1000,  # Expected 1000, but will get 500
                config=config,
                state=state,
                sftp=sftp,
                transcoder=AsyncMock(spec=Transcoder),
                server=server,
            )

        # Should still report failure
        server.report_failed.assert_called_once()
        assert "size mismatch" in server.report_failed.call_args[1]["reason"]


class TestTranscodeEmptyStderr:
    """Tests for transcode with empty stderr."""

    @pytest.mark.asyncio
    async def test_transcode_failure_with_empty_stderr(self, tmp_path: Path) -> None:
        """Test transcode handles failure with empty stderr."""
        from transcode_client.transcode import TranscodeError, Transcoder

        transcoder = Transcoder(quality=18)

        input_file = tmp_path / "input.mkv"
        input_file.write_bytes(b"fake video")
        output_file = tmp_path / "output.mkv"

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=10.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
        ):
            mock_process = MagicMock()
            mock_process.returncode = 1  # Failure

            # Empty stdout
            async def readline() -> bytes:
                return b""

            mock_stdout = MagicMock()
            mock_stdout.readline = readline
            mock_process.stdout = mock_stdout

            # Empty stderr
            async def read_stderr() -> bytes:
                return b""

            mock_stderr = MagicMock()
            mock_stderr.read = read_stderr
            mock_process.stderr = mock_stderr

            async def wait() -> None:
                pass

            mock_process.wait = wait

            with patch("asyncio.create_subprocess_exec", return_value=mock_process):
                with pytest.raises(TranscodeError, match="Unknown error"):
                    await transcoder.transcode(input_file, output_file)


class TestTranscodeCancelledDuringLoop:
    """Tests for transcode cancelled during main loop."""

    @pytest.mark.asyncio
    async def test_transcode_cancelled_during_progress_loop(self, tmp_path: Path) -> None:
        """Test transcode handles cancellation during progress reading."""
        from transcode_client.transcode import TranscodeCancelledError, Transcoder

        transcoder = Transcoder(quality=18)

        input_file = tmp_path / "input.mkv"
        input_file.write_bytes(b"fake video")
        output_file = tmp_path / "output.mkv"

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=10.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
        ):
            mock_process = MagicMock()
            mock_process.returncode = 0
            mock_process.terminate = MagicMock()
            mock_process.kill = MagicMock()

            # After first line, set cancelled flag
            call_count = 0

            async def readline() -> bytes:
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    return b"out_time_ms=1000000\n"
                # Set cancelled before returning empty to trigger check
                transcoder._cancelled = True
                return b"out_time_ms=2000000\n"

            mock_stdout = MagicMock()
            mock_stdout.readline = readline
            mock_process.stdout = mock_stdout

            async def read_stderr() -> bytes:
                return b""

            mock_stderr = MagicMock()
            mock_stderr.read = read_stderr
            mock_process.stderr = mock_stderr

            async def wait() -> None:
                pass

            mock_process.wait = wait

            with patch("asyncio.create_subprocess_exec", return_value=mock_process):
                with pytest.raises(TranscodeCancelledError):
                    await transcoder.transcode(input_file, output_file)


class TestTranscodeOSError:
    """Tests for transcode OSError handling."""

    @pytest.mark.asyncio
    async def test_transcode_handles_oserror(self, tmp_path: Path) -> None:
        """Test transcode handles OSError during transcoding."""
        from transcode_client.transcode import TranscodeError, Transcoder

        transcoder = Transcoder(quality=18)

        input_file = tmp_path / "input.mkv"
        input_file.write_bytes(b"fake video")
        output_file = tmp_path / "output.mkv"

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=10.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
            patch("asyncio.create_subprocess_exec", side_effect=OSError("Disk full")),
            pytest.raises(TranscodeError, match="OS error"),
        ):
            await transcoder.transcode(input_file, output_file)


class TestTranscodeStderrTaskCancelled:
    """Tests for stderr task being cancelled."""

    @pytest.mark.asyncio
    async def test_transcode_stderr_task_cancelled(self, tmp_path: Path) -> None:
        """Test transcode handles stderr task being cancelled."""
        from transcode_client.transcode import Transcoder

        transcoder = Transcoder(quality=18)

        input_file = tmp_path / "input.mkv"
        input_file.write_bytes(b"fake video")
        output_file = tmp_path / "output.mkv"

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=10.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
        ):
            mock_process = MagicMock()
            mock_process.returncode = 0

            # Stdout returns empty immediately
            async def readline() -> bytes:
                return b""

            mock_stdout = MagicMock()
            mock_stdout.readline = readline
            mock_process.stdout = mock_stdout

            # Stderr task will be cancelled
            async def read_stderr() -> bytes:
                raise asyncio.CancelledError()

            mock_stderr = MagicMock()
            mock_stderr.read = read_stderr
            mock_process.stderr = mock_stderr

            async def wait() -> None:
                pass

            mock_process.wait = wait

            with patch("asyncio.create_subprocess_exec", return_value=mock_process):
                output_file.write_bytes(b"output")
                await transcoder.transcode(input_file, output_file)

                # Should complete successfully even with cancelled stderr task


class TestTranscodeProcessWaitTimeout:
    """Tests for process wait timeout after completion."""

    @pytest.mark.asyncio
    async def test_transcode_process_wait_timeout(self, tmp_path: Path) -> None:
        """Test transcode handles process wait timeout after stdout ends."""
        from transcode_client.transcode import TranscodeError, Transcoder

        transcoder = Transcoder(quality=18)

        input_file = tmp_path / "input.mkv"
        input_file.write_bytes(b"fake video")
        output_file = tmp_path / "output.mkv"

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=10.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
        ):
            mock_process = MagicMock()
            mock_process.returncode = 0
            mock_process.terminate = MagicMock()
            mock_process.kill = MagicMock()

            async def readline() -> bytes:
                return b""

            mock_stdout = MagicMock()
            mock_stdout.readline = readline
            mock_process.stdout = mock_stdout

            async def read_stderr() -> bytes:
                return b""

            mock_stderr = MagicMock()
            mock_stderr.read = read_stderr
            mock_process.stderr = mock_stderr

            # wait() will timeout (but use short sleep since test controls wait_for)
            async def slow_wait() -> None:
                await asyncio.sleep(0.01)  # Short sleep, real timeout controlled by mock

            mock_process.wait = slow_wait

            original_wait_for = asyncio.wait_for
            call_count = 0

            async def selective_wait_for(
                coro: Awaitable[Any], timeout: float
            ) -> Any:
                nonlocal call_count
                call_count += 1
                # Only timeout on the 30-second wait_for (the process completion wait)
                if timeout == 30.0:
                    await coro  # need to consume the coroutine
                    raise TimeoutError()
                return await original_wait_for(coro, timeout)

            with patch("asyncio.create_subprocess_exec", return_value=mock_process):
                with patch("asyncio.wait_for", side_effect=selective_wait_for):
                    with pytest.raises(TranscodeError, match="did not exit cleanly"):
                        await transcoder.transcode(input_file, output_file)


class TestTranscodeLongErrorTruncation:
    """Tests for long error message truncation."""

    @pytest.mark.asyncio
    async def test_transcode_truncates_long_error(self, tmp_path: Path) -> None:
        """Test transcode truncates very long error messages."""
        from transcode_client.transcode import TranscodeError, Transcoder

        transcoder = Transcoder(quality=18)

        input_file = tmp_path / "input.mkv"
        input_file.write_bytes(b"fake video")
        output_file = tmp_path / "output.mkv"

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=10.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
        ):
            mock_process = MagicMock()
            mock_process.returncode = 1  # Failure

            async def readline() -> bytes:
                return b""

            mock_stdout = MagicMock()
            mock_stdout.readline = readline
            mock_process.stdout = mock_stdout

            # Return very long error
            long_error = "x" * 3000

            async def read_stderr() -> bytes:
                return long_error.encode()

            mock_stderr = MagicMock()
            mock_stderr.read = read_stderr
            mock_process.stderr = mock_stderr

            async def wait() -> None:
                pass

            mock_process.wait = wait

            with patch("asyncio.create_subprocess_exec", return_value=mock_process):
                with pytest.raises(TranscodeError) as exc_info:
                    await transcoder.transcode(input_file, output_file)

                # Error should mention truncation
                assert "truncated" in str(exc_info.value)


class TestMainWorkDirException:
    """Tests for main.py work directory creation failure."""

    @pytest.mark.asyncio
    async def test_lifespan_work_dir_failure(self, tmp_path: Path) -> None:
        """Test lifespan handles work directory creation failure."""
        import os

        from fastapi import FastAPI

        from transcode_client.main import lifespan

        # Create a config file
        config_data = {
            "server_url": "http://example.com",
            "ssh_host": "host",
            "ssh_user": "user",
            "outbox_remote_path": "/out",
            "inbox_remote_path": "/in",
            "work_dir": "/nonexistent/readonly/path",
            "log_dir": str(tmp_path / "logs"),
        }

        config_file = tmp_path / "config.json"
        with open(config_file, "w") as f:
            json.dump(config_data, f)

        app = FastAPI()

        with patch.dict(os.environ, {"CONFIG_PATH": str(config_file)}), patch(
            "transcode_client.main.ensure_work_directories",
            side_effect=PermissionError("Cannot create directories"),
        ), pytest.raises(PermissionError):
            async with lifespan(app):
                pass


class TestJobWorkerDownloadFileNotFound:
    """Tests for downloaded file not found."""

    @pytest.mark.asyncio
    async def test_execute_job_download_file_disappears(self, tmp_path: Path) -> None:
        """Test execute_job handles case where file disappears after download."""
        from transcode_client.config import Config
        from transcode_client.server import ServerClient
        from transcode_client.sftp import SFTPManager
        from transcode_client.state import StateManager
        from transcode_client.transcode import Transcoder
        from transcode_client.workers.job_worker import execute_job

        config = Config(
            server_url="http://example.com",
            ssh_host="host",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
        )

        state = StateManager()
        await state.start_job("test-job", "test.mkv", "/path")

        sftp = AsyncMock(spec=SFTPManager)
        server = AsyncMock(spec=ServerClient)

        config.input_dir.mkdir(parents=True, exist_ok=True)

        # Mock download that doesn't actually create the file
        async def mock_download(*args: object, **kwargs: object) -> None:
            pass  # File not created

        sftp.download_with_retry = mock_download

        await execute_job(
            job_id="test-job",
            filename="test.mkv",
            original_path="/path",
            file_size=1000,
            config=config,
            state=state,
            sftp=sftp,
            transcoder=AsyncMock(spec=Transcoder),
            server=server,
        )

        server.report_failed.assert_called_once()
        assert "Downloaded file not found" in server.report_failed.call_args[1]["reason"]
