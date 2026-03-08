"""Tests for SFTP module."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from transcode_client.sftp import SFTPError, SFTPManager, SFTPTimeoutError


class TestSFTPManager:
    """Tests for SFTPManager class."""

    def test_init(self) -> None:
        """Test SFTPManager initialization."""
        manager = SFTPManager(
            host="example-server",
            port=22,
            user="transcode",
            key_path="/path/to/key",
        )

        assert manager.host == "example-server"
        assert manager.port == 22
        assert manager.user == "transcode"
        assert manager.key_path == "/path/to/key"

    def test_init_no_key(self) -> None:
        """Test SFTPManager initialization without key path."""
        manager = SFTPManager(
            host="example-server",
            port=22,
            user="transcode",
        )

        assert manager.key_path is None

    @patch("transcode_client.sftp.paramiko")
    def test_create_client(self, mock_paramiko: MagicMock) -> None:
        """Test SSH client creation."""
        manager = SFTPManager("host", 22, "user")
        client = manager._create_client()

        mock_paramiko.SSHClient.assert_called_once()
        client.set_missing_host_key_policy.assert_called_once()

    @patch("transcode_client.sftp.paramiko")
    def test_connect_with_key(self, mock_paramiko: MagicMock) -> None:
        """Test connection with SSH key."""
        manager = SFTPManager("host", 22, "user", "/path/to/key", timeout=300)
        client = MagicMock()

        manager._connect(client)

        client.connect.assert_called_once_with(
            hostname="host",
            port=22,
            username="user",
            timeout=300,
            banner_timeout=300,
            auth_timeout=300,
            key_filename="/path/to/key",
        )

    @patch("transcode_client.sftp.paramiko")
    def test_connect_without_key(self, mock_paramiko: MagicMock) -> None:
        """Test connection without SSH key (uses agent)."""
        manager = SFTPManager("host", 22, "user", timeout=300)
        client = MagicMock()

        manager._connect(client)

        client.connect.assert_called_once_with(
            hostname="host",
            port=22,
            username="user",
            timeout=300,
            banner_timeout=300,
            auth_timeout=300,
        )

    @patch("transcode_client.sftp.paramiko")
    def test_connect_auth_error(self, mock_paramiko: MagicMock) -> None:
        """Test connection with authentication error."""
        mock_paramiko.AuthenticationException = Exception
        manager = SFTPManager("host", 22, "user")
        client = MagicMock()
        client.connect.side_effect = mock_paramiko.AuthenticationException("Auth failed")

        with pytest.raises(SFTPError, match="SSH authentication failed"):
            manager._connect(client)

    @patch("transcode_client.sftp.paramiko")
    def test_download_sync(self, mock_paramiko: MagicMock, tmp_path: Path) -> None:
        """Test synchronous download."""
        manager = SFTPManager("host", 22, "user")

        mock_client = MagicMock()
        mock_sftp = MagicMock()
        mock_stat = MagicMock()
        mock_stat.st_size = 1000

        mock_paramiko.SSHClient.return_value = mock_client
        mock_client.open_sftp.return_value = mock_sftp
        mock_sftp.stat.return_value = mock_stat

        local_path = tmp_path / "downloaded_file.mkv"

        manager._download_sync("/remote/file.mkv", local_path)

        mock_sftp.get.assert_called_once()
        mock_sftp.close.assert_called_once()
        mock_client.close.assert_called_once()

    @patch("transcode_client.sftp.paramiko")
    def test_upload_sync(self, mock_paramiko: MagicMock, tmp_path: Path) -> None:
        """Test synchronous upload."""
        manager = SFTPManager("host", 22, "user")

        # Create a test file
        local_path = tmp_path / "file_to_upload.mkv"
        local_path.write_bytes(b"test content")

        mock_client = MagicMock()
        mock_sftp = MagicMock()

        mock_paramiko.SSHClient.return_value = mock_client
        mock_client.open_sftp.return_value = mock_sftp

        manager._upload_sync(local_path, "/remote/file.mkv")

        mock_sftp.put.assert_called_once()
        mock_sftp.close.assert_called_once()
        mock_client.close.assert_called_once()

    def test_upload_sync_file_not_found(self, tmp_path: Path) -> None:
        """Test upload with non-existent file."""
        manager = SFTPManager("host", 22, "user")
        local_path = tmp_path / "nonexistent.mkv"

        with pytest.raises(SFTPError, match="Local file not found"):
            manager._upload_sync(local_path, "/remote/file.mkv")

    @pytest.mark.asyncio
    @patch("transcode_client.sftp.paramiko")
    async def test_download_async(self, mock_paramiko: MagicMock, tmp_path: Path) -> None:
        """Test async download wrapper."""
        manager = SFTPManager("host", 22, "user")

        mock_client = MagicMock()
        mock_sftp = MagicMock()
        mock_stat = MagicMock()
        mock_stat.st_size = 1000

        mock_paramiko.SSHClient.return_value = mock_client
        mock_client.open_sftp.return_value = mock_sftp
        mock_sftp.stat.return_value = mock_stat

        local_path = tmp_path / "downloaded_file.mkv"

        await manager.download("/remote/file.mkv", local_path)

        mock_sftp.get.assert_called_once()

    @pytest.mark.asyncio
    @patch("transcode_client.sftp.paramiko")
    async def test_download_with_retry_success(
        self, mock_paramiko: MagicMock, tmp_path: Path
    ) -> None:
        """Test download with retry succeeds on first attempt."""
        manager = SFTPManager("host", 22, "user")

        mock_client = MagicMock()
        mock_sftp = MagicMock()
        mock_stat = MagicMock()
        mock_stat.st_size = 1000

        mock_paramiko.SSHClient.return_value = mock_client
        mock_client.open_sftp.return_value = mock_sftp
        mock_sftp.stat.return_value = mock_stat

        local_path = tmp_path / "downloaded_file.mkv"

        await manager.download_with_retry("/remote/file.mkv", local_path, max_retries=3)

        # Should only be called once (no retries needed)
        assert mock_paramiko.SSHClient.call_count == 1

    @pytest.mark.asyncio
    async def test_download_with_retry_failure(self, tmp_path: Path) -> None:
        """Test download with retry fails after max attempts."""
        manager = SFTPManager("host", 22, "user")

        local_path = tmp_path / "downloaded_file.mkv"

        # Mock the download method to always raise an SFTPError
        async def mock_download_fail(*args: object, **kwargs: object) -> None:
            raise SFTPError("Connection failed")

        with (
            patch.object(manager, "download", side_effect=mock_download_fail),
            pytest.raises(SFTPError, match="Download failed after 3 attempts"),
        ):
            await manager.download_with_retry(
                "/remote/file.mkv", local_path, max_retries=3
            )

    def test_close(self) -> None:
        """Test closing the manager shuts down executor."""
        manager = SFTPManager("host", 22, "user")
        manager.close()
        # No error means success


class TestSFTPManagerTimeoutErrors:
    """Tests for SFTP timeout handling."""

    def test_connect_timeout(self) -> None:
        """Test connection timeout raises SFTPTimeoutError."""

        manager = SFTPManager("host", 22, "user")
        client = MagicMock()
        client.connect.side_effect = TimeoutError("Connection timed out")

        with pytest.raises(SFTPTimeoutError, match="Connection timed out"):
            manager._connect(client)

    def test_connect_ssh_exception(self) -> None:
        """Test SSH exception raises SFTPError."""
        import paramiko

        manager = SFTPManager("host", 22, "user")
        client = MagicMock()
        client.connect.side_effect = paramiko.SSHException("SSH error")

        with pytest.raises(SFTPError, match="SSH connection error"):
            manager._connect(client)

    def test_connect_network_error(self) -> None:
        """Test network error raises SFTPError."""
        manager = SFTPManager("host", 22, "user")
        client = MagicMock()
        client.connect.side_effect = OSError("Network unreachable")

        with pytest.raises(SFTPError, match="Network error"):
            manager._connect(client)

    @patch("transcode_client.sftp.paramiko")
    def test_download_sync_timeout_during_transfer(self, mock_paramiko: MagicMock, tmp_path: Path) -> None:
        """Test download timeout during transfer."""
        manager = SFTPManager("host", 22, "user")

        mock_client = MagicMock()
        mock_sftp = MagicMock()
        mock_stat = MagicMock()
        mock_stat.st_size = 1000

        mock_paramiko.SSHClient.return_value = mock_client
        mock_client.open_sftp.return_value = mock_sftp
        mock_sftp.stat.return_value = mock_stat
        mock_sftp.get.side_effect = TimeoutError("Transfer timed out")

        local_path = tmp_path / "downloaded_file.mkv"

        with pytest.raises(SFTPTimeoutError, match="Download timed out"):
            manager._download_sync("/remote/file.mkv", local_path)

    @patch("transcode_client.sftp.paramiko")
    def test_download_sync_timeout_outer(self, mock_paramiko: MagicMock, tmp_path: Path) -> None:
        """Test download timeout at connection level."""
        manager = SFTPManager("host", 22, "user")

        mock_client = MagicMock()
        mock_paramiko.SSHClient.return_value = mock_client
        mock_client.open_sftp.side_effect = TimeoutError("Connection timed out")

        local_path = tmp_path / "downloaded_file.mkv"

        with pytest.raises(SFTPTimeoutError, match="Download timed out"):
            manager._download_sync("/remote/file.mkv", local_path)

    @patch("transcode_client.sftp.paramiko")
    def test_upload_sync_timeout_during_transfer(self, mock_paramiko: MagicMock, tmp_path: Path) -> None:
        """Test upload timeout during transfer."""
        manager = SFTPManager("host", 22, "user")

        local_path = tmp_path / "file_to_upload.mkv"
        local_path.write_bytes(b"test content")

        mock_client = MagicMock()
        mock_sftp = MagicMock()

        mock_paramiko.SSHClient.return_value = mock_client
        mock_client.open_sftp.return_value = mock_sftp
        mock_sftp.put.side_effect = TimeoutError("Transfer timed out")

        with pytest.raises(SFTPTimeoutError, match="Upload timed out"):
            manager._upload_sync(local_path, "/remote/file.mkv")

    @patch("transcode_client.sftp.paramiko")
    def test_upload_sync_timeout_outer(self, mock_paramiko: MagicMock, tmp_path: Path) -> None:
        """Test upload timeout at connection level."""
        manager = SFTPManager("host", 22, "user")

        local_path = tmp_path / "file_to_upload.mkv"
        local_path.write_bytes(b"test content")

        mock_client = MagicMock()
        mock_paramiko.SSHClient.return_value = mock_client
        mock_client.open_sftp.side_effect = TimeoutError("Connection timed out")

        with pytest.raises(SFTPTimeoutError, match="Upload timed out"):
            manager._upload_sync(local_path, "/remote/file.mkv")


class TestSFTPManagerRetryLogic:
    """Tests for SFTP retry logic."""

    @pytest.mark.asyncio
    async def test_download_with_retry_partial_file_cleanup(self, tmp_path: Path) -> None:
        """Test partial file is cleaned up on retry."""
        manager = SFTPManager("host", 22, "user")
        local_path = tmp_path / "downloaded_file.mkv"

        call_count = 0

        async def mock_download_with_partial(*args: object, **kwargs: object) -> None:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # First attempt: create partial file then fail
                local_path.write_bytes(b"partial content")
                raise SFTPError("Connection failed")
            elif call_count == 2:
                # Second attempt: verify partial was cleaned up, then succeed
                assert not local_path.exists(), "Partial file should be removed"
                local_path.write_bytes(b"complete content")

        with (
            patch.object(manager, "download", side_effect=mock_download_with_partial),
            patch("asyncio.sleep", new_callable=AsyncMock),
        ):
            await manager.download_with_retry("/remote/file.mkv", local_path, max_retries=3)

        assert local_path.exists()
        assert local_path.read_bytes() == b"complete content"
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_download_with_retry_exponential_backoff(self, tmp_path: Path) -> None:
        """Test exponential backoff in download retry."""
        manager = SFTPManager("host", 22, "user")
        local_path = tmp_path / "downloaded_file.mkv"

        call_count = 0

        async def mock_download_fail(*args: object, **kwargs: object) -> None:
            nonlocal call_count
            call_count += 1
            raise SFTPError("Connection failed")

        sleep_calls: list[float] = []

        async def mock_sleep(delay: float) -> None:
            sleep_calls.append(delay)

        with (
            patch.object(manager, "download", side_effect=mock_download_fail),
            patch("asyncio.sleep", side_effect=mock_sleep),
            pytest.raises(SFTPError, match="Download failed after 4 attempts"),
        ):
            await manager.download_with_retry(
                "/remote/file.mkv", local_path,
                max_retries=4,
                base_delay=1.0,
                max_delay=10.0,
            )

        # Should have 3 sleeps (between attempts, not after last)
        assert len(sleep_calls) == 3
        assert sleep_calls[0] == 1.0   # 1 * 2^0
        assert sleep_calls[1] == 2.0   # 1 * 2^1
        assert sleep_calls[2] == 4.0   # 1 * 2^2

    @pytest.mark.asyncio
    async def test_download_with_retry_max_delay_cap(self, tmp_path: Path) -> None:
        """Test max_delay caps exponential backoff."""
        manager = SFTPManager("host", 22, "user")
        local_path = tmp_path / "downloaded_file.mkv"

        async def mock_download_fail(*args: object, **kwargs: object) -> None:
            raise SFTPError("Connection failed")

        sleep_calls: list[float] = []

        async def mock_sleep(delay: float) -> None:
            sleep_calls.append(delay)

        with (
            patch.object(manager, "download", side_effect=mock_download_fail),
            patch("asyncio.sleep", side_effect=mock_sleep),
            pytest.raises(SFTPError, match="Download failed after 5 attempts"),
        ):
            await manager.download_with_retry(
                "/remote/file.mkv", local_path,
                max_retries=5,
                base_delay=1.0,
                max_delay=3.0,  # Cap at 3 seconds
            )

        # Delays should be: 1, 2, 3, 3 (capped)
        assert sleep_calls == [1.0, 2.0, 3.0, 3.0]

    @pytest.mark.asyncio
    async def test_upload_with_retry_success_after_failures(self, tmp_path: Path) -> None:
        """Test upload succeeds after initial failures."""
        manager = SFTPManager("host", 22, "user")
        local_path = tmp_path / "file_to_upload.mkv"
        local_path.write_bytes(b"test content")

        call_count = 0

        async def mock_upload(*args: object, **kwargs: object) -> None:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise SFTPError("Connection failed")
            # Third attempt succeeds

        with (
            patch.object(manager, "upload", side_effect=mock_upload),
            patch("asyncio.sleep", new_callable=AsyncMock),
        ):
            await manager.upload_with_retry(local_path, "/remote/file.mkv", max_retries=3)

        assert call_count == 3

    @pytest.mark.asyncio
    async def test_upload_with_retry_all_failures(self, tmp_path: Path) -> None:
        """Test upload fails after all retries exhausted."""
        manager = SFTPManager("host", 22, "user")
        local_path = tmp_path / "file_to_upload.mkv"
        local_path.write_bytes(b"test content")

        async def mock_upload_fail(*args: object, **kwargs: object) -> None:
            raise SFTPError("Connection failed")

        with (
            patch.object(manager, "upload", side_effect=mock_upload_fail),
            patch("asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(SFTPError, match="Upload failed after 3 attempts"),
        ):
            await manager.upload_with_retry(local_path, "/remote/file.mkv", max_retries=3)

    @pytest.mark.asyncio
    async def test_upload_with_retry_exponential_backoff(self, tmp_path: Path) -> None:
        """Test exponential backoff in upload retry."""
        manager = SFTPManager("host", 22, "user")
        local_path = tmp_path / "file_to_upload.mkv"
        local_path.write_bytes(b"test content")

        async def mock_upload_fail(*args: object, **kwargs: object) -> None:
            raise SFTPError("Connection failed")

        sleep_calls: list[float] = []

        async def mock_sleep(delay: float) -> None:
            sleep_calls.append(delay)

        with (
            patch.object(manager, "upload", side_effect=mock_upload_fail),
            patch("asyncio.sleep", side_effect=mock_sleep),
            pytest.raises(SFTPError, match="Upload failed after 4 attempts"),
        ):
            await manager.upload_with_retry(
                local_path, "/remote/file.mkv",
                max_retries=4,
                base_delay=2.0,
                max_delay=20.0,
            )

        # Should have 3 sleeps with exponential backoff
        assert len(sleep_calls) == 3
        assert sleep_calls[0] == 2.0   # 2 * 2^0
        assert sleep_calls[1] == 4.0   # 2 * 2^1
        assert sleep_calls[2] == 8.0   # 2 * 2^2


class TestSFTPManagerProgressCallback:
    """Tests for progress callback handling."""

    @patch("transcode_client.sftp.paramiko")
    def test_download_with_progress_callback(self, mock_paramiko: MagicMock, tmp_path: Path) -> None:
        """Test download calls progress callback."""
        manager = SFTPManager("host", 22, "user")

        mock_client = MagicMock()
        mock_sftp = MagicMock()
        mock_stat = MagicMock()
        mock_stat.st_size = 1000

        mock_paramiko.SSHClient.return_value = mock_client
        mock_client.open_sftp.return_value = mock_sftp
        mock_sftp.stat.return_value = mock_stat

        local_path = tmp_path / "downloaded_file.mkv"

        progress_calls: list[tuple[int, int]] = []

        def progress_callback(transferred: int, total: int) -> None:
            progress_calls.append((transferred, total))

        manager._download_sync("/remote/file.mkv", local_path, progress_callback)

        # Callback should be passed to sftp.get
        call_args = mock_sftp.get.call_args
        assert call_args[1].get("callback") is progress_callback or call_args[0][2] is progress_callback

    @patch("transcode_client.sftp.paramiko")
    def test_download_no_progress_callback(self, mock_paramiko: MagicMock, tmp_path: Path) -> None:
        """Test download without progress callback."""
        manager = SFTPManager("host", 22, "user")

        mock_client = MagicMock()
        mock_sftp = MagicMock()
        mock_stat = MagicMock()
        mock_stat.st_size = 1000

        mock_paramiko.SSHClient.return_value = mock_client
        mock_client.open_sftp.return_value = mock_sftp
        mock_sftp.stat.return_value = mock_stat

        local_path = tmp_path / "downloaded_file.mkv"

        manager._download_sync("/remote/file.mkv", local_path, None)

        # sftp.get should be called without callback
        mock_sftp.get.assert_called_once()

    @patch("transcode_client.sftp.paramiko")
    def test_download_zero_size_file(self, mock_paramiko: MagicMock, tmp_path: Path) -> None:
        """Test download of zero-size file doesn't use callback."""
        manager = SFTPManager("host", 22, "user")

        mock_client = MagicMock()
        mock_sftp = MagicMock()
        mock_stat = MagicMock()
        mock_stat.st_size = 0  # Zero-size file

        mock_paramiko.SSHClient.return_value = mock_client
        mock_client.open_sftp.return_value = mock_sftp
        mock_sftp.stat.return_value = mock_stat

        local_path = tmp_path / "downloaded_file.mkv"

        def progress_callback(transferred: int, total: int) -> None:
            pass  # Should not be called

        manager._download_sync("/remote/file.mkv", local_path, progress_callback)

        # sftp.get should be called without callback for zero-size files
        mock_sftp.get.assert_called_once()
        # Check that callback was not passed
        call_args = mock_sftp.get.call_args
        assert len(call_args[0]) == 2  # Only remote and local paths

    @patch("transcode_client.sftp.paramiko")
    def test_upload_with_progress_callback(self, mock_paramiko: MagicMock, tmp_path: Path) -> None:
        """Test upload calls progress callback."""
        manager = SFTPManager("host", 22, "user")

        local_path = tmp_path / "file_to_upload.mkv"
        local_path.write_bytes(b"test content")

        mock_client = MagicMock()
        mock_sftp = MagicMock()

        mock_paramiko.SSHClient.return_value = mock_client
        mock_client.open_sftp.return_value = mock_sftp

        progress_calls: list[tuple[int, int]] = []

        def progress_callback(transferred: int, total: int) -> None:
            progress_calls.append((transferred, total))

        manager._upload_sync(local_path, "/remote/file.mkv", progress_callback)

        # Callback should be passed to sftp.put
        call_args = mock_sftp.put.call_args
        assert call_args[1].get("callback") is progress_callback or call_args[0][2] is progress_callback
