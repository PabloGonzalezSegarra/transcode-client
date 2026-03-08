"""Tests for server client module."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from transcode_client.server import (
    ServerClient,
    ServerError,
)


class TestServerClient:
    """Tests for ServerClient class."""

    def test_init(self) -> None:
        """Test ServerClient initialization."""
        client = ServerClient("http://example-server:8764")
        assert client.server_url == "http://example-server:8764"
        assert client.timeout == 30.0

    def test_init_trailing_slash_removed(self) -> None:
        """Test trailing slash is removed from URL."""
        client = ServerClient("http://example-server:8764/")
        assert client.server_url == "http://example-server:8764"

    @pytest.mark.asyncio
    async def test_report_progress_success(self) -> None:
        """Test successful progress report."""
        client = ServerClient("http://example.com")

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(return_value=mock_response)

        with patch.object(client, "_get_client", return_value=mock_http_client):
            await client.report_progress("job-123", 50.0)

            mock_http_client.post.assert_called_once_with(
                "http://example.com/job/progress",
                json={"job_id": "job-123", "percent": 50.0},
            )

    @pytest.mark.asyncio
    async def test_report_progress_failure_silent(self) -> None:
        """Test that progress report failure doesn't raise."""
        import httpx

        client = ServerClient("http://example.com")

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(side_effect=httpx.HTTPError("Connection failed"))

        with patch.object(client, "_get_client", return_value=mock_http_client):
            # Should not raise
            await client.report_progress("job-123", 50.0)

    @pytest.mark.asyncio
    async def test_report_complete_success(self) -> None:
        """Test successful completion report."""
        client = ServerClient("http://example.com")

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(return_value=mock_response)

        with patch.object(client, "_get_client", return_value=mock_http_client):
            await client.report_complete("job-123", "movie.mkv", 1000000, max_retries=3)

            mock_http_client.post.assert_called_once_with(
                "http://example.com/job/complete",
                json={"job_id": "job-123", "filename": "movie.mkv", "file_size": 1000000},
            )

    @pytest.mark.asyncio
    async def test_report_complete_retry(self) -> None:
        """Test completion report with retries."""
        import httpx

        client = ServerClient("http://example.com")

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        # Fail twice, then succeed
        mock_http_client.post = AsyncMock(
            side_effect=[
                httpx.HTTPError("Error 1"),
                httpx.HTTPError("Error 2"),
                mock_response,
            ]
        )

        with patch.object(client, "_get_client", return_value=mock_http_client):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                await client.report_complete(
                    "job-123", "movie.mkv", 1000000, max_retries=5, retry_delay=0.1
                )

            assert mock_http_client.post.call_count == 3

    @pytest.mark.asyncio
    async def test_report_complete_max_retries_exceeded(self) -> None:
        """Test completion report fails after max retries."""
        import httpx

        client = ServerClient("http://example.com")

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(side_effect=httpx.HTTPError("Connection failed"))

        with (
            patch.object(client, "_get_client", return_value=mock_http_client),
            patch("asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(ServerError, match="Failed to report completion"),
        ):
            await client.report_complete(
                "job-123", "movie.mkv", 1000000, max_retries=3, retry_delay=0.1
            )

    @pytest.mark.asyncio
    async def test_report_failed_success(self) -> None:
        """Test successful failure report."""
        client = ServerClient("http://example.com")

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(return_value=mock_response)

        with patch.object(client, "_get_client", return_value=mock_http_client):
            await client.report_failed("job-123", "Download failed")

            mock_http_client.post.assert_called_once_with(
                "http://example.com/job/failed",
                json={"job_id": "job-123", "reason": "Download failed"},
            )

    @pytest.mark.asyncio
    async def test_report_failed_retries_silently(self) -> None:
        """Test that failure report retries and doesn't raise."""
        import httpx

        client = ServerClient("http://example.com")

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(side_effect=httpx.HTTPError("Connection failed"))

        with patch.object(client, "_get_client", return_value=mock_http_client):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                # Should not raise even after all retries fail
                await client.report_failed(
                    "job-123", "Some error", max_retries=3, retry_delay=0.1
                )

            assert mock_http_client.post.call_count == 3

    @pytest.mark.asyncio
    async def test_close(self) -> None:
        """Test closing the client."""
        client = ServerClient("http://example.com")

        mock_http_client = AsyncMock()

        with patch("transcode_client.server.httpx.AsyncClient", return_value=mock_http_client):
            # Get client to create it
            await client._get_client()
            # Close it
            await client.close()

            mock_http_client.aclose.assert_called_once()


class TestServerClientTimeoutErrors:
    """Tests for timeout error handling."""

    @pytest.mark.asyncio
    async def test_report_progress_timeout(self) -> None:
        """Test progress report handles timeout silently."""
        client = ServerClient("http://example.com")

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(side_effect=httpx.TimeoutException("Timeout"))

        with patch.object(client, "_get_client", return_value=mock_http_client):
            # Should not raise
            await client.report_progress("job-123", 50.0)

    @pytest.mark.asyncio
    async def test_report_progress_connect_error(self) -> None:
        """Test progress report handles connection error silently."""
        client = ServerClient("http://example.com")

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))

        with patch.object(client, "_get_client", return_value=mock_http_client):
            # Should not raise
            await client.report_progress("job-123", 50.0)

    @pytest.mark.asyncio
    async def test_report_progress_unexpected_error(self) -> None:
        """Test progress report handles unexpected errors silently."""
        client = ServerClient("http://example.com")

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(side_effect=Exception("Unexpected"))

        with patch.object(client, "_get_client", return_value=mock_http_client):
            # Should not raise
            await client.report_progress("job-123", 50.0)

    @pytest.mark.asyncio
    async def test_report_complete_timeout_retry(self) -> None:
        """Test completion report retries on timeout."""
        client = ServerClient("http://example.com")

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(
            side_effect=[
                httpx.TimeoutException("Timeout"),
                mock_response,
            ]
        )

        with patch.object(client, "_get_client", return_value=mock_http_client):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                await client.report_complete(
                    "job-123", "movie.mkv", 1000000, max_retries=3, retry_delay=0.1
                )

            assert mock_http_client.post.call_count == 2

    @pytest.mark.asyncio
    async def test_report_complete_connect_error_retry(self) -> None:
        """Test completion report retries on connection error."""
        client = ServerClient("http://example.com")

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(
            side_effect=[
                httpx.ConnectError("Connection refused"),
                mock_response,
            ]
        )

        with patch.object(client, "_get_client", return_value=mock_http_client):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                await client.report_complete(
                    "job-123", "movie.mkv", 1000000, max_retries=3, retry_delay=0.1
                )

            assert mock_http_client.post.call_count == 2

    @pytest.mark.asyncio
    async def test_report_complete_unexpected_error_retry(self) -> None:
        """Test completion report retries on unexpected error."""
        client = ServerClient("http://example.com")

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(
            side_effect=[
                Exception("Unexpected"),
                mock_response,
            ]
        )

        with patch.object(client, "_get_client", return_value=mock_http_client):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                await client.report_complete(
                    "job-123", "movie.mkv", 1000000, max_retries=3, retry_delay=0.1
                )

            assert mock_http_client.post.call_count == 2

    @pytest.mark.asyncio
    async def test_report_complete_infinite_retry(self) -> None:
        """Test completion report with infinite retries eventually succeeds."""
        client = ServerClient("http://example.com")

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        # Fail 5 times then succeed
        mock_http_client.post = AsyncMock(
            side_effect=[
                httpx.HTTPError("Error 1"),
                httpx.HTTPError("Error 2"),
                httpx.HTTPError("Error 3"),
                httpx.HTTPError("Error 4"),
                httpx.HTTPError("Error 5"),
                mock_response,
            ]
        )

        with patch.object(client, "_get_client", return_value=mock_http_client):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                await client.report_complete(
                    "job-123", "movie.mkv", 1000000, max_retries=-1, retry_delay=0.1
                )

            assert mock_http_client.post.call_count == 6

    @pytest.mark.asyncio
    async def test_report_complete_exponential_backoff(self) -> None:
        """Test exponential backoff with max delay cap."""
        client = ServerClient("http://example.com")

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(
            side_effect=[
                httpx.HTTPError("Error 1"),
                httpx.HTTPError("Error 2"),
                httpx.HTTPError("Error 3"),
                mock_response,
            ]
        )

        sleep_calls: list[float] = []

        async def mock_sleep(delay: float) -> None:
            sleep_calls.append(delay)

        with (
            patch.object(client, "_get_client", return_value=mock_http_client),
            patch("asyncio.sleep", side_effect=mock_sleep),
        ):
            await client.report_complete(
                "job-123", "movie.mkv", 1000000,
                max_retries=5,
                retry_delay=1.0,
                max_delay=5.0,
            )

        # Should have 3 sleeps with exponential backoff: 1, 2, 4 (capped at 5)
        assert len(sleep_calls) == 3
        assert sleep_calls[0] == 1.0
        assert sleep_calls[1] == 2.0
        assert sleep_calls[2] == 4.0


class TestServerClientFailedReporting:
    """Tests for failure reporting."""

    @pytest.mark.asyncio
    async def test_report_failed_timeout_retry(self) -> None:
        """Test failure report retries on timeout."""
        client = ServerClient("http://example.com")

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(
            side_effect=[
                httpx.TimeoutException("Timeout"),
                mock_response,
            ]
        )

        with patch.object(client, "_get_client", return_value=mock_http_client):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                await client.report_failed(
                    "job-123", "Download failed", max_retries=3, retry_delay=0.1
                )

            assert mock_http_client.post.call_count == 2

    @pytest.mark.asyncio
    async def test_report_failed_connect_error_retry(self) -> None:
        """Test failure report retries on connection error."""
        client = ServerClient("http://example.com")

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(
            side_effect=[
                httpx.ConnectError("Connection refused"),
                mock_response,
            ]
        )

        with patch.object(client, "_get_client", return_value=mock_http_client):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                await client.report_failed(
                    "job-123", "Download failed", max_retries=3, retry_delay=0.1
                )

            assert mock_http_client.post.call_count == 2

    @pytest.mark.asyncio
    async def test_report_failed_unexpected_error_retry(self) -> None:
        """Test failure report retries on unexpected error."""
        client = ServerClient("http://example.com")

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(
            side_effect=[
                Exception("Unexpected"),
                mock_response,
            ]
        )

        with patch.object(client, "_get_client", return_value=mock_http_client):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                await client.report_failed(
                    "job-123", "Download failed", max_retries=3, retry_delay=0.1
                )

            assert mock_http_client.post.call_count == 2

    @pytest.mark.asyncio
    async def test_report_failed_exponential_backoff(self) -> None:
        """Test exponential backoff in failure reporting."""
        client = ServerClient("http://example.com")

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(side_effect=httpx.HTTPError("Connection failed"))

        sleep_calls: list[float] = []

        async def mock_sleep(delay: float) -> None:
            sleep_calls.append(delay)

        with (
            patch.object(client, "_get_client", return_value=mock_http_client),
            patch("asyncio.sleep", side_effect=mock_sleep),
        ):
            await client.report_failed(
                "job-123", "Some error",
                max_retries=4,
                retry_delay=1.0,
                max_delay=10.0,
            )

        # Should have sleeps between retries (not after last attempt)
        assert len(sleep_calls) == 3
        assert sleep_calls[0] == 1.0
        assert sleep_calls[1] == 2.0
        assert sleep_calls[2] == 4.0

    @pytest.mark.asyncio
    async def test_report_failed_all_retries_exhausted(self) -> None:
        """Test failure report exhausts all retries without raising."""
        client = ServerClient("http://example.com")

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(side_effect=httpx.HTTPError("Connection failed"))

        with patch.object(client, "_get_client", return_value=mock_http_client):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                # Should not raise even after all retries fail
                await client.report_failed(
                    "job-123", "Some error", max_retries=3, retry_delay=0.1
                )

            assert mock_http_client.post.call_count == 3
