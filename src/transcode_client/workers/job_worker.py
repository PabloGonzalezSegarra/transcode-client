"""Job execution worker for transcoding tasks."""

import asyncio
import contextlib
import logging

from transcode_client.config import Config, cleanup_work_directories, ensure_work_directories
from transcode_client.server import ServerClient
from transcode_client.sftp import SFTPError, SFTPManager
from transcode_client.state import ClientState, StateManager
from transcode_client.transcode import (
    TranscodeCancelledError,
    TranscodeError,
    Transcoder,
    TranscodeTimeoutError,
)

logger = logging.getLogger(__name__)


class JobExecutionError(Exception):
    """Error during job execution."""

    pass


async def execute_job(
    job_id: str,
    filename: str,
    original_path: str,  # noqa: ARG001 - kept for API consistency and logging
    file_size: int,
    config: Config,
    state: StateManager,
    sftp: SFTPManager,
    transcoder: Transcoder,
    server: ServerClient,
) -> None:
    """Execute a complete transcoding job.

    This function handles the entire job lifecycle:
    1. Download source file via SFTP
    2. Verify downloaded file
    3. Transcode using ffmpeg
    4. Upload result via SFTP
    5. Notify server of completion

    Args:
        job_id: Unique job identifier
        filename: Name of the file to transcode
        original_path: Original path on server (for logging/reference)
        file_size: Expected file size in bytes
        config: Application configuration
        state: State manager for tracking progress
        sftp: SFTP manager for file transfers
        transcoder: Transcoder for video conversion
        server: Server client for notifications
    """
    # Set up progress reporting task
    progress_task: asyncio.Task[None] | None = None

    try:
        # Validate filename to prevent path traversal
        # This duplicates API validation as defense-in-depth
        if not filename or not filename.strip():
            raise JobExecutionError("Invalid filename: empty or whitespace")
        if "/" in filename or "\\" in filename:
            raise JobExecutionError("Invalid filename: contains path separators")
        if filename.startswith("."):
            raise JobExecutionError("Invalid filename: starts with dot")
        if "\x00" in filename:
            raise JobExecutionError("Invalid filename: contains null byte")

        logger.info("Starting job %s: %s", job_id, filename)

        # Ensure work directories exist
        input_dir, output_dir = ensure_work_directories(config)
        input_path = input_dir / filename
        output_path = output_dir / filename

        # Step 1: Download file
        await state.set_state(ClientState.DOWNLOADING)
        logger.info("Downloading %s from server", filename)

        remote_path = f"{config.outbox_remote_path}/{filename}"

        # Track logged milestones to avoid duplicates
        logged_milestones: set[int] = set()

        def log_download_progress(transferred: int, total: int) -> None:
            """Log download progress at milestones."""
            if total > 0:
                percent = (transferred / total) * 100
                for milestone in [25, 50, 75, 100]:
                    if percent >= milestone and milestone not in logged_milestones:
                        logged_milestones.add(milestone)
                        logger.info("Download progress: %d%%", milestone)

        try:
            await sftp.download_with_retry(
                remote_path=remote_path,
                local_path=input_path,
                max_retries=config.transfer_retry_count,
                progress_callback=log_download_progress,
            )
        except SFTPError as e:
            raise JobExecutionError(f"Download failed: {e}") from e

        # Verify downloaded file exists and check size
        if not input_path.exists():
            raise JobExecutionError("Downloaded file not found after download completed")

        # Verify downloaded file size
        actual_size = input_path.stat().st_size
        if actual_size != file_size:
            # Clean up the mismatched file
            try:
                input_path.unlink()
            except OSError:
                pass
            raise JobExecutionError(
                f"Downloaded file size mismatch: expected {file_size}, got {actual_size}"
            )

        logger.info("Download complete: %s (%d bytes)", filename, actual_size)

        # Step 2: Transcode
        await state.set_state(ClientState.TRANSCODING)
        logger.info("Starting transcode: %s", filename)

        # Start progress reporter
        progress_task = asyncio.create_task(
            progress_reporter(
                job_id=job_id,
                state=state,
                server=server,
                interval=config.progress_report_interval_seconds,
            )
        )

        async def on_progress(percent: float) -> None:
            """Update state with transcode progress."""
            await state.update_progress(percent)

        try:
            await transcoder.transcode(
                input_path=input_path,
                output_path=output_path,
                on_progress=on_progress,
            )
        except TranscodeTimeoutError as e:
            raise JobExecutionError(f"Transcode timed out: {e}") from e
        except TranscodeCancelledError as e:
            raise JobExecutionError(f"Transcode cancelled: {e}") from e
        except TranscodeError as e:
            raise JobExecutionError(f"Transcode failed: {e}") from e

        # Stop progress reporter
        progress_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await progress_task
        progress_task = None

        # Send final 100% progress
        await server.report_progress(job_id, 100.0)

        # Verify output file
        if not output_path.exists():
            raise JobExecutionError("Output file not found after transcode")

        output_size = output_path.stat().st_size
        if output_size == 0:
            raise JobExecutionError("Output file is empty")

        logger.info("Transcode complete: %s (%d bytes)", filename, output_size)

        # Step 3: Upload
        await state.set_state(ClientState.UPLOADING)
        logger.info("Uploading %s to server", filename)

        remote_upload_path = f"{config.inbox_remote_path}/{filename}"

        # Track logged milestones to avoid duplicates
        upload_logged_milestones: set[int] = set()

        def log_upload_progress(transferred: int, total: int) -> None:
            """Log upload progress at milestones."""
            if total > 0:
                percent = (transferred / total) * 100
                for milestone in [25, 50, 75, 100]:
                    if percent >= milestone and milestone not in upload_logged_milestones:
                        upload_logged_milestones.add(milestone)
                        logger.info("Upload progress: %d%%", milestone)

        try:
            await sftp.upload_with_retry(
                local_path=output_path,
                remote_path=remote_upload_path,
                max_retries=config.transfer_retry_count,
                progress_callback=log_upload_progress,
            )
        except SFTPError as e:
            raise JobExecutionError(f"Upload failed: {e}") from e

        logger.info("Upload complete: %s", filename)

        # Step 4: Notify server
        await state.set_state(ClientState.NOTIFYING)
        logger.info("Notifying server of completion")

        await server.report_complete(
            job_id=job_id,
            filename=filename,
            size=output_size,
            max_retries=-1,  # Retry indefinitely
        )

        logger.info("Job %s completed successfully", job_id)

    except JobExecutionError as e:
        logger.error("Job %s failed: %s", job_id, e)
        await server.report_failed(job_id=job_id, reason=str(e))

    except Exception as e:
        logger.exception("Job %s failed with unexpected error: %s", job_id, e)
        await server.report_failed(job_id=job_id, reason=f"Unexpected error: {e}")

    finally:
        # Cancel progress reporter if still running
        if progress_task is not None:
            progress_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await progress_task

        # Clean up work directories
        try:
            cleanup_work_directories(config)
            logger.debug("Work directories cleaned up")
        except Exception as e:
            logger.warning("Failed to clean up work directories: %s", e)

        # Return to idle state
        await state.finish_job()
        logger.info("Job %s finished, returning to idle", job_id)


async def progress_reporter(
    job_id: str,
    state: StateManager,
    server: ServerClient,
    interval: int,
) -> None:
    """Periodically report progress to the server.

    This runs as a background task during transcoding and reports
    the current progress percentage at regular intervals.

    Note: This reads state properties directly without locking. This is safe because:
    - Single attribute reads are atomic in CPython's GIL
    - We run in the same asyncio event loop as state updates
    - Slightly stale progress values are acceptable for reporting

    Args:
        job_id: Current job ID
        state: State manager to read progress from
        server: Server client for sending reports
        interval: Reporting interval in seconds
    """
    try:
        while True:
            await asyncio.sleep(interval)

            # Only report if still transcoding
            if state.state == ClientState.TRANSCODING:
                percent = state.progress_percent
                logger.debug("Reporting progress: %.1f%%", percent)
                await server.report_progress(job_id, percent)

    except asyncio.CancelledError:
        # Normal cancellation when transcoding completes
        pass
