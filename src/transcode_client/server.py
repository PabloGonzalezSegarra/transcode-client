"""HTTP client for communicating with the transcode server."""

import asyncio
import logging

import httpx

logger = logging.getLogger(__name__)


class ServerError(Exception):
    """Error communicating with the server."""

    pass


class ServerTimeoutError(ServerError):
    """Timeout communicating with the server."""

    pass


class ServerUnavailableError(ServerError):
    """Server is unreachable."""

    pass


class ServerClient:
    """HTTP client for reporting status to the transcode server.

    Handles progress updates, completion notifications, and failure reports.
    This class is not thread-safe; use a single instance per asyncio event loop.
    """

    def __init__(
        self,
        server_url: str,
        timeout: float = 30.0,
        max_retries: int = 5,
    ) -> None:
        """Initialize server client.

        Args:
            server_url: Base URL of the transcode server
            timeout: Request timeout in seconds
            max_retries: Default maximum retries for operations
        """
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: httpx.AsyncClient | None = None
        self._closed = False
        self._lock = asyncio.Lock()

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        async with self._lock:
            if self._closed:
                raise ServerError("Client has been closed")
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=self.timeout)
            return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        async with self._lock:
            self._closed = True
            if self._client:
                await self._client.aclose()
                self._client = None

    async def report_progress(self, job_id: str, percent: float) -> None:
        """Report job progress to the server.

        Args:
            job_id: Unique job identifier
            percent: Progress percentage (0-100)

        Note:
            Failures are logged but not raised, as progress updates
            are non-critical.
        """
        try:
            client = await self._get_client()
            response = await client.post(
                f"{self.server_url}/job/progress",
                json={"job_id": job_id, "percent": percent},
            )
            response.raise_for_status()
            logger.debug("Reported progress: %.1f%%", percent)
        except httpx.TimeoutException as e:
            logger.warning("Timeout reporting progress: %s", e)
        except httpx.ConnectError as e:
            logger.warning("Connection error reporting progress: %s", e)
        except httpx.HTTPError as e:
            logger.warning("Failed to report progress: %s", e)
        except Exception as e:
            logger.warning("Unexpected error reporting progress: %s", e)

    async def report_complete(
        self,
        job_id: str,
        filename: str,
        size: int,
        max_retries: int = -1,
        retry_delay: float = 5.0,
        max_delay: float = 300.0,
    ) -> None:
        """Report job completion to the server.

        Args:
            job_id: Unique job identifier
            filename: Name of the transcoded file
            size: Size of the transcoded file in bytes
            max_retries: Maximum retry attempts (-1 for infinite)
            retry_delay: Initial delay between retries in seconds
            max_delay: Maximum delay between retries in seconds

        Raises:
            ServerError: If all retry attempts fail (only if max_retries >= 0)
        """
        attempt = 0
        current_delay = retry_delay
        while True:
            try:
                client = await self._get_client()
                response = await client.post(
                    f"{self.server_url}/job/complete",
                    json={
                        "job_id": job_id,
                        "filename": filename,
                        "file_size": size,
                    },
                )
                response.raise_for_status()
                logger.info("Reported completion for job %s", job_id)
                return
            except httpx.TimeoutException as e:
                attempt += 1
                logger.warning(
                    "Timeout reporting completion (attempt %d): %s",
                    attempt,
                    e,
                )
            except httpx.ConnectError as e:
                attempt += 1
                logger.warning(
                    "Connection error reporting completion (attempt %d): %s",
                    attempt,
                    e,
                )
            except httpx.HTTPError as e:
                attempt += 1
                logger.warning(
                    "Failed to report completion (attempt %d): %s",
                    attempt,
                    e,
                )
            except Exception as e:
                attempt += 1
                logger.warning(
                    "Unexpected error reporting completion (attempt %d): %s",
                    attempt,
                    e,
                )

            if max_retries >= 0 and attempt >= max_retries:
                raise ServerError(
                    f"Failed to report completion after {max_retries} attempts"
                )

            logger.info("Retrying completion report in %.1f seconds...", current_delay)
            await asyncio.sleep(current_delay)
            # Exponential backoff with cap
            current_delay = min(current_delay * 2, max_delay)

    async def report_failed(
        self,
        job_id: str,
        reason: str,
        max_retries: int = 5,
        retry_delay: float = 5.0,
        max_delay: float = 60.0,
    ) -> None:
        """Report job failure to the server.

        Args:
            job_id: Unique job identifier
            reason: Failure reason/message
            max_retries: Maximum retry attempts
            retry_delay: Initial delay between retries in seconds
            max_delay: Maximum delay between retries in seconds
        """
        current_delay = retry_delay
        for attempt in range(max_retries):
            try:
                client = await self._get_client()
                response = await client.post(
                    f"{self.server_url}/job/failed",
                    json={"job_id": job_id, "reason": reason},
                )
                response.raise_for_status()
                logger.info("Reported failure for job %s: %s", job_id, reason)
                return
            except httpx.TimeoutException as e:
                logger.warning(
                    "Timeout reporting failure (attempt %d/%d): %s",
                    attempt + 1,
                    max_retries,
                    e,
                )
            except httpx.ConnectError as e:
                logger.warning(
                    "Connection error reporting failure (attempt %d/%d): %s",
                    attempt + 1,
                    max_retries,
                    e,
                )
            except httpx.HTTPError as e:
                logger.warning(
                    "Failed to report failure (attempt %d/%d): %s",
                    attempt + 1,
                    max_retries,
                    e,
                )
            except Exception as e:
                logger.warning(
                    "Unexpected error reporting failure (attempt %d/%d): %s",
                    attempt + 1,
                    max_retries,
                    e,
                )

            if attempt < max_retries - 1:
                logger.info("Retrying failure report in %.1f seconds...", current_delay)
                await asyncio.sleep(current_delay)
                current_delay = min(current_delay * 2, max_delay)

        # Log but don't raise - we've done our best to report
        logger.error(
            "Could not report failure to server after %d attempts",
            max_retries,
        )
