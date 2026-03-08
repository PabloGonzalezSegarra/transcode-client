"""SFTP file transfer using paramiko."""

import asyncio
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import paramiko

logger = logging.getLogger(__name__)


class SFTPError(Exception):
    """Error during SFTP operations."""

    pass


class SFTPTimeoutError(SFTPError):
    """Timeout during SFTP operations."""

    pass


class SFTPManager:
    """Manages SFTP connections and file transfers.

    Uses paramiko for SSH/SFTP connections with SSH key authentication.
    All blocking operations are run in a thread pool to avoid blocking
    the async event loop.
    """

    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        key_path: str | None = None,
        timeout: int = 300,
    ) -> None:
        """Initialize SFTP manager.

        Args:
            host: SSH server hostname or IP
            port: SSH server port
            user: SSH username
            key_path: Path to private key file (None to use SSH agent)
            timeout: Connection and operation timeout in seconds
        """
        self.host = host
        self.port = port
        self.user = user
        self.key_path = key_path
        self.timeout = timeout
        self._executor = ThreadPoolExecutor(max_workers=2)

    def _create_client(self) -> paramiko.SSHClient:
        """Create and configure SSH client.

        Returns:
            Configured SSHClient ready for connection
            
        Note:
            Uses AutoAddPolicy for host key verification. In production environments
            where security is critical, consider using RejectPolicy or WarningPolicy
            with pre-configured known_hosts file. AutoAddPolicy is used here for
            ease of deployment in trusted internal networks.
        """
        client = paramiko.SSHClient()
        # Load system host keys if available
        try:
            client.load_system_host_keys()
        except Exception:
            pass  # System host keys may not be available
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        return client

    def _connect(self, client: paramiko.SSHClient) -> None:
        """Connect the SSH client to the server.

        Args:
            client: SSHClient to connect

        Raises:
            SFTPError: If connection fails
            SFTPTimeoutError: If connection times out
        """
        try:
            connect_kwargs: dict[str, str | int | None] = {
                "hostname": self.host,
                "port": self.port,
                "username": self.user,
                "timeout": self.timeout,
                "banner_timeout": self.timeout,
                "auth_timeout": self.timeout,
            }

            if self.key_path:
                connect_kwargs["key_filename"] = self.key_path
            # If no key_path, paramiko will try SSH agent automatically

            client.connect(**connect_kwargs)  # type: ignore[arg-type]
        except paramiko.AuthenticationException as e:
            raise SFTPError(f"SSH authentication failed: {e}") from e
        except paramiko.SSHException as e:
            raise SFTPError(f"SSH connection error: {e}") from e
        except TimeoutError as e:
            raise SFTPTimeoutError(f"Connection timed out to {self.host}:{self.port}") from e
        except OSError as e:
            raise SFTPError(f"Network error connecting to {self.host}:{self.port}: {e}") from e

    def _download_sync(
        self,
        remote_path: str,
        local_path: Path,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> None:
        """Synchronous download implementation.

        Args:
            remote_path: Path on remote server
            local_path: Local destination path
            progress_callback: Optional callback(bytes_transferred, total_bytes)

        Raises:
            SFTPError: If download fails
            SFTPTimeoutError: If operation times out
        """
        client = self._create_client()
        try:
            self._connect(client)
            sftp = client.open_sftp()
            # Set socket timeout for data transfer
            channel = sftp.get_channel()
            if channel:
                channel.settimeout(self.timeout)

            try:
                # Get file size for progress reporting
                file_stat = sftp.stat(remote_path)
                total_size = file_stat.st_size if file_stat.st_size is not None else 0

                logger.info(
                    "Downloading %s (%d bytes) to %s",
                    remote_path,
                    total_size,
                    local_path,
                )

                # Create parent directories if needed
                local_path.parent.mkdir(parents=True, exist_ok=True)

                # Download with progress callback
                if progress_callback and total_size > 0:
                    sftp.get(remote_path, str(local_path), callback=progress_callback)
                else:
                    sftp.get(remote_path, str(local_path))

                logger.info("Download complete: %s", local_path)

            except TimeoutError as e:
                raise SFTPTimeoutError(f"Download timed out for {remote_path}") from e
            finally:
                sftp.close()
        except SFTPError:
            # Re-raise SFTP errors (including those from _connect)
            raise
        except TimeoutError as e:
            raise SFTPTimeoutError(f"Download timed out for {remote_path}") from e
        except OSError as e:
            # OSError can be raised by paramiko for various SFTP errors
            raise SFTPError(f"SFTP operation failed: {e}") from e
        finally:
            client.close()

    def _upload_sync(
        self,
        local_path: Path,
        remote_path: str,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> None:
        """Synchronous upload implementation.

        Args:
            local_path: Local file path
            remote_path: Destination path on remote server
            progress_callback: Optional callback(bytes_transferred, total_bytes)

        Raises:
            SFTPError: If upload fails
            SFTPTimeoutError: If operation times out
        """
        if not local_path.exists():
            raise SFTPError(f"Local file not found: {local_path}")

        total_size = local_path.stat().st_size

        client = self._create_client()
        try:
            self._connect(client)
            sftp = client.open_sftp()
            # Set socket timeout for data transfer
            channel = sftp.get_channel()
            if channel:
                channel.settimeout(self.timeout)

            try:
                logger.info(
                    "Uploading %s (%d bytes) to %s",
                    local_path,
                    total_size,
                    remote_path,
                )

                # Upload with progress callback
                if progress_callback and total_size > 0:
                    sftp.put(str(local_path), remote_path, callback=progress_callback)
                else:
                    sftp.put(str(local_path), remote_path)

                logger.info("Upload complete: %s", remote_path)

            except TimeoutError as e:
                raise SFTPTimeoutError(f"Upload timed out for {remote_path}") from e
            except OSError as e:
                raise SFTPError(f"SFTP upload operation failed: {e}") from e
            finally:
                sftp.close()
        except SFTPError:
            # Re-raise SFTP errors (including those from _connect)
            raise
        except TimeoutError as e:
            raise SFTPTimeoutError(f"Upload timed out for {remote_path}") from e
        except OSError as e:
            raise SFTPError(f"SFTP operation failed: {e}") from e
        finally:
            client.close()

    async def download(
        self,
        remote_path: str,
        local_path: Path,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> None:
        """Download a file from the remote server.

        Args:
            remote_path: Path on remote server
            local_path: Local destination path
            progress_callback: Optional callback(bytes_transferred, total_bytes)

        Raises:
            SFTPError: If download fails after retries
        """
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            self._executor,
            self._download_sync,
            remote_path,
            local_path,
            progress_callback,
        )

    async def upload(
        self,
        local_path: Path,
        remote_path: str,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> None:
        """Upload a file to the remote server.

        Args:
            local_path: Local file path
            remote_path: Destination path on remote server
            progress_callback: Optional callback(bytes_transferred, total_bytes)

        Raises:
            SFTPError: If upload fails after retries
        """
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            self._executor,
            self._upload_sync,
            local_path,
            remote_path,
            progress_callback,
        )

    async def download_with_retry(
        self,
        remote_path: str,
        local_path: Path,
        max_retries: int = 3,
        progress_callback: Callable[[int, int], None] | None = None,
        base_delay: float = 2.0,
        max_delay: float = 60.0,
    ) -> None:
        """Download a file with retry logic and exponential backoff.

        Args:
            remote_path: Path on remote server
            local_path: Local destination path
            max_retries: Maximum number of retry attempts
            progress_callback: Optional callback(bytes_transferred, total_bytes)
            base_delay: Base delay for exponential backoff in seconds
            max_delay: Maximum delay between retries in seconds

        Raises:
            SFTPError: If download fails after all retries
        """
        last_error: Exception | None = None

        for attempt in range(max_retries):
            try:
                # Remove partial file from previous failed attempt
                if local_path.exists() and attempt > 0:
                    local_path.unlink()
                    logger.debug("Removed partial file from previous attempt: %s", local_path)

                await self.download(remote_path, local_path, progress_callback)
                return
            except SFTPError as e:
                last_error = e
                logger.warning(
                    "Download attempt %d/%d failed: %s",
                    attempt + 1,
                    max_retries,
                    e,
                )
                if attempt < max_retries - 1:
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    logger.info("Retrying download in %.1f seconds...", delay)
                    await asyncio.sleep(delay)

        raise SFTPError(
            f"Download failed after {max_retries} attempts: {last_error}"
        )

    async def upload_with_retry(
        self,
        local_path: Path,
        remote_path: str,
        max_retries: int = 3,
        progress_callback: Callable[[int, int], None] | None = None,
        base_delay: float = 2.0,
        max_delay: float = 60.0,
    ) -> None:
        """Upload a file with retry logic and exponential backoff.

        Args:
            local_path: Local file path
            remote_path: Destination path on remote server
            max_retries: Maximum number of retry attempts
            progress_callback: Optional callback(bytes_transferred, total_bytes)
            base_delay: Base delay for exponential backoff in seconds
            max_delay: Maximum delay between retries in seconds

        Raises:
            SFTPError: If upload fails after all retries
        """
        last_error: Exception | None = None

        for attempt in range(max_retries):
            try:
                await self.upload(local_path, remote_path, progress_callback)
                return
            except SFTPError as e:
                last_error = e
                logger.warning(
                    "Upload attempt %d/%d failed: %s",
                    attempt + 1,
                    max_retries,
                    e,
                )
                if attempt < max_retries - 1:
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    logger.info("Retrying upload in %.1f seconds...", delay)
                    await asyncio.sleep(delay)

        raise SFTPError(
            f"Upload failed after {max_retries} attempts: {last_error}"
        )

    def close(self) -> None:
        """Shutdown the thread pool executor.
        
        This should be called during application shutdown to ensure
        all threads are properly terminated.
        """
        try:
            self._executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            # Executor may already be shut down
            pass
