"""Video transcoding using ffmpeg with NVENC GPU acceleration."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

from transcode_client.probe import (
    ProbeError,
    all_audio_is_aac,
    get_audio_codecs,
    get_duration,
    parse_ffmpeg_progress,
)

logger = logging.getLogger(__name__)


class TranscodeError(Exception):
    """Error during transcoding."""

    pass


class TranscodeTimeoutError(TranscodeError):
    """Timeout during transcoding (no progress for too long)."""

    pass


class TranscodeCancelledError(TranscodeError):
    """Transcoding was cancelled."""

    pass


# Default bitrate for AAC audio encoding
DEFAULT_AAC_AUDIO_BITRATE = "640k"


class Transcoder:
    """Handles video transcoding using ffmpeg with h264_nvenc.

    Uses NVIDIA GPU acceleration for H.264 encoding with configurable
    quality settings.
    """

    def __init__(
        self,
        quality: int = 18,
        timeout: int = 0,
        audio_bitrate: str = DEFAULT_AAC_AUDIO_BITRATE,
    ) -> None:
        """Initialize transcoder with quality setting.

        Args:
            quality: CQ value for h264_nvenc (0-51, lower = higher quality)
            timeout: Maximum time without progress before timing out (0 = no timeout)
            audio_bitrate: Bitrate for AAC audio encoding (e.g., "640k")
        """
        self.quality = quality
        self.timeout = timeout
        self.audio_bitrate = audio_bitrate
        self._process: asyncio.subprocess.Process | None = None
        self._cancelled = False

    def _build_command(self, input_path: Path, output_path: Path, copy_audio: bool = False) -> list[str]:
        """Build the ffmpeg command.

        Args:
            input_path: Input video file path
            output_path: Output video file path
            copy_audio: If True, copy audio streams; if False, encode to AAC

        Returns:
            List of command arguments for ffmpeg
        """
        cmd = [
            "ffmpeg",
            "-i", str(input_path),
            "-c:v", "h264_nvenc",
            "-rc", "vbr",
            "-cq", str(self.quality),
            "-qmin", "1",
            "-b:v", "0",
            "-profile:v", "high",
            "-level", "4.1",
            "-pix_fmt", "yuv420p",
        ]

        if copy_audio:
            cmd.extend(["-c:a", "copy"])
        else:
            cmd.extend(["-c:a", "aac", "-b:a", self.audio_bitrate])

        cmd.extend([
            "-c:s", "copy",
            "-map", "0",
            "-movflags", "+faststart",
            "-progress", "pipe:1",
            "-y",
            str(output_path),
        ])

        return cmd

    async def cancel(self) -> None:
        """Cancel the current transcoding operation.

        Terminates the ffmpeg process gracefully if running.
        """
        self._cancelled = True
        if self._process is not None:
            logger.info("Cancelling transcode operation...")
            try:
                self._process.terminate()
                # Give it a moment to terminate gracefully
                try:
                    await asyncio.wait_for(self._process.wait(), timeout=5.0)
                except TimeoutError:
                    logger.warning("ffmpeg did not terminate gracefully, killing...")
                    self._process.kill()
            except ProcessLookupError:
                pass  # Process already terminated

    async def transcode(
        self,
        input_path: Path,
        output_path: Path,
        on_progress: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        """Transcode a video file using GPU acceleration.

        Args:
            input_path: Input video file path
            output_path: Output video file path
            on_progress: Optional async callback for progress updates (0-100)

        Raises:
            TranscodeError: If transcoding fails
            TranscodeTimeoutError: If no progress for too long
            TranscodeCancelledError: If transcoding was cancelled
        """
        self._cancelled = False

        if not input_path.exists():
            raise TranscodeError(f"Input file not found: {input_path}")

        # Get duration for progress calculation
        try:
            duration = await get_duration(input_path)
            logger.info("Input duration: %.2f seconds", duration)
        except ProbeError as e:
            logger.warning("Could not determine input duration: %s", e)
            duration = 0

        # Check audio codecs to decide whether to copy or encode
        copy_audio = False
        try:
            audio_codecs = await get_audio_codecs(input_path)
            if audio_codecs:
                logger.info("Audio codecs found: %s", ", ".join(audio_codecs))
                copy_audio = all_audio_is_aac(audio_codecs)
                if copy_audio:
                    logger.info("All audio is AAC, will copy audio streams")
                else:
                    logger.info("Non-AAC audio found, will encode to AAC at %s", self.audio_bitrate)
            else:
                logger.info("No audio streams found")
        except ProbeError as e:
            logger.warning("Could not detect audio codecs, will encode to AAC: %s", e)

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = self._build_command(input_path, output_path, copy_audio=copy_audio)
        logger.info("Starting transcode: %s -> %s", input_path.name, output_path.name)
        logger.debug("ffmpeg command: %s", " ".join(cmd))

        try:
            self._process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            loop = asyncio.get_running_loop()
            last_progress = 0.0
            last_progress_time = loop.time()
            stderr_lines: list[str] = []

            # Start a task to drain stderr to prevent buffer deadlock
            # ffmpeg writes to both stdout and stderr simultaneously
            async def drain_stderr() -> list[str]:
                lines: list[str] = []
                if self._process and self._process.stderr:
                    data = await self._process.stderr.read()
                    if data:
                        lines = data.decode(errors="replace").strip().split("\n")
                return lines

            stderr_task = asyncio.create_task(drain_stderr())

            # Read stdout for progress (-progress pipe:1)
            while True:
                if self._cancelled:
                    stderr_task.cancel()
                    raise TranscodeCancelledError("Transcoding was cancelled")

                if self._process.stdout is None:
                    break

                # Use a timeout for reading lines to check for hangs
                try:
                    line = await asyncio.wait_for(
                        self._process.stdout.readline(),
                        timeout=60.0,  # 60 seconds per line read
                    )
                except TimeoutError:
                    current_time = loop.time()
                    if self.timeout > 0 and (current_time - last_progress_time) > self.timeout:
                        logger.error("Transcode timeout: no progress for %d seconds", self.timeout)
                        stderr_task.cancel()
                        await self._terminate_process()
                        self._cleanup_partial_file(output_path)
                        raise TranscodeTimeoutError(
                            f"No progress for {self.timeout} seconds"
                        ) from None
                    continue

                if not line:
                    break

                line_str = line.decode(errors="replace").strip()
                if not line_str:
                    continue

                # Parse progress
                current_time_pos = parse_ffmpeg_progress(line_str)
                if current_time_pos is not None and duration > 0:
                    progress = min(100.0, (current_time_pos / duration) * 100)

                    # Update last progress time
                    last_progress_time = loop.time()

                    # Only report significant progress changes
                    if progress - last_progress >= 1.0 or progress >= 100:
                        # Log at key milestones (check before updating last_progress)
                        if progress >= 25 and last_progress < 25:
                            logger.info("Progress: 25%%")
                        elif progress >= 50 and last_progress < 50:
                            logger.info("Progress: 50%%")
                        elif progress >= 75 and last_progress < 75:
                            logger.info("Progress: 75%%")

                        last_progress = progress
                        if on_progress:
                            await on_progress(progress)

            # Collect stderr from the drain task
            try:
                stderr_lines = await stderr_task
            except asyncio.CancelledError:
                stderr_lines = []

            # Wait for process to complete with a reasonable timeout
            # Even if transcoding is done, the process should exit quickly
            try:
                await asyncio.wait_for(self._process.wait(), timeout=30.0)
            except TimeoutError:
                logger.warning("Process did not exit within 30 seconds, terminating")
                await self._terminate_process()
                self._cleanup_partial_file(output_path)
                raise TranscodeError("Process did not exit cleanly after completion")

            if self._cancelled:
                self._cleanup_partial_file(output_path)
                raise TranscodeCancelledError("Transcoding was cancelled")

            if self._process.returncode != 0:
                # Limit error message to avoid logging excessive data
                # Note: stderr may contain file paths which is acceptable for debugging
                error_msg = "\n".join(stderr_lines[-10:]) if stderr_lines else "Unknown error"
                # Truncate very long error messages
                if len(error_msg) > 2000:
                    error_msg = error_msg[:2000] + "... (truncated)"
                self._cleanup_partial_file(output_path)
                raise TranscodeError(f"ffmpeg failed with code {self._process.returncode}: {error_msg}")

            # Verify output file was created
            if not output_path.exists():
                raise TranscodeError("Output file was not created")

            output_size = output_path.stat().st_size
            if output_size == 0:
                self._cleanup_partial_file(output_path)
                raise TranscodeError("Output file is empty")

            logger.info(
                "Transcode complete: %s (%.2f MB)",
                output_path.name,
                output_size / (1024 * 1024),
            )

            # Final progress callback
            if on_progress:
                await on_progress(100.0)

        except FileNotFoundError as e:
            raise TranscodeError("ffmpeg not found. Is ffmpeg installed?") from e
        except OSError as e:
            # Handle disk full, permission errors, etc.
            self._cleanup_partial_file(output_path)
            raise TranscodeError(f"OS error during transcoding: {e}") from e
        finally:
            self._process = None

    async def _terminate_process(self) -> None:
        """Terminate the ffmpeg process."""
        if self._process is not None:
            try:
                self._process.terminate()
                try:
                    await asyncio.wait_for(self._process.wait(), timeout=5.0)
                except TimeoutError:
                    self._process.kill()
            except ProcessLookupError:
                pass

    def _cleanup_partial_file(self, output_path: Path) -> None:
        """Remove partial output file on failure.

        Args:
            output_path: Path to the output file to clean up.
        """
        if output_path.exists():
            try:
                output_path.unlink()
                logger.info("Cleaned up partial output file: %s", output_path)
            except Exception as e:
                logger.warning("Failed to clean up partial file %s: %s", output_path, e)


async def check_nvenc_available() -> bool:
    """Check if NVIDIA nvenc encoder is available.

    Returns:
        True if h264_nvenc is available, False otherwise
    """
    try:
        process = await asyncio.create_subprocess_exec(
            "ffmpeg", "-hide_banner", "-encoders",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await process.communicate()

        return b"h264_nvenc" in stdout

    except FileNotFoundError:
        return False


async def check_nvidia_gpu() -> bool:
    """Check if NVIDIA GPU is available using nvidia-smi.

    Returns:
        True if nvidia-smi runs successfully, False otherwise
    """
    try:
        process = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await process.communicate()
        return process.returncode == 0

    except FileNotFoundError:
        return False
