"""ffprobe wrapper for extracting video metadata."""

import asyncio
import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# Default timeout for ffprobe operations (seconds)
DEFAULT_FFPROBE_TIMEOUT = 30.0

# Module-level timeout that can be configured
_ffprobe_timeout: float = DEFAULT_FFPROBE_TIMEOUT


def set_ffprobe_timeout(timeout: float) -> None:
    """Set the timeout for ffprobe operations.

    Args:
        timeout: Timeout in seconds (must be >= 5.0)
    """
    global _ffprobe_timeout
    if timeout < 5.0:
        raise ValueError("ffprobe timeout must be at least 5 seconds")
    _ffprobe_timeout = timeout


def get_ffprobe_timeout() -> float:
    """Get the current ffprobe timeout."""
    return _ffprobe_timeout


class ProbeError(Exception):
    """Error during video probing."""

    pass


async def _run_ffprobe(file_path: Path, extra_args: list[str]) -> dict:
    """Run ffprobe and return parsed JSON output.

    Args:
        file_path: Path to the media file
        extra_args: Additional ffprobe arguments

    Returns:
        Parsed JSON output from ffprobe

    Raises:
        ProbeError: If ffprobe fails or times out
    """
    if not file_path.exists():
        raise ProbeError(f"File not found: {file_path}")

    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        *extra_args,
        str(file_path),
    ]

    process: asyncio.subprocess.Process | None = None
    try:
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=_ffprobe_timeout,
        )

        if process.returncode != 0:
            error_msg = stderr.decode() if stderr else "Unknown error"
            raise ProbeError(f"ffprobe failed: {error_msg}")

        return json.loads(stdout.decode())

    except TimeoutError:
        # Kill the process if it's still running
        if process is not None:
            try:
                process.kill()
                await process.wait()
            except ProcessLookupError:
                pass
        raise ProbeError(f"ffprobe timed out after {_ffprobe_timeout}s") from None
    except json.JSONDecodeError as e:
        raise ProbeError(f"Failed to parse ffprobe output: {e}") from e
    except FileNotFoundError as e:
        raise ProbeError("ffprobe not found. Is ffmpeg installed?") from e


async def get_duration(file_path: Path) -> float:
    """Get the duration of a video file in seconds.

    Uses ffprobe to extract the duration from the video file.

    Args:
        file_path: Path to the video file

    Returns:
        Duration in seconds

    Raises:
        ProbeError: If ffprobe fails or duration cannot be determined
    """
    data = await _run_ffprobe(file_path, ["-show_format"])
    duration_str = data.get("format", {}).get("duration")

    if duration_str is None:
        raise ProbeError("Duration not found in ffprobe output")

    return float(duration_str)


def parse_time_to_seconds(time_str: str) -> float:
    """Parse ffmpeg time format to seconds.

    Handles formats like:
    - "00:01:30.50" (HH:MM:SS.ms)
    - "01:30.50" (MM:SS.ms)
    - "90.50" (seconds.ms)

    Args:
        time_str: Time string from ffmpeg output

    Returns:
        Time in seconds

    Raises:
        ValueError: If time string format is invalid
    """
    # Try HH:MM:SS.ms format
    match = re.match(r"(\d+):(\d+):(\d+(?:\.\d+)?)", time_str)
    if match:
        hours, minutes, seconds = match.groups()
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    # Try MM:SS.ms format
    match = re.match(r"(\d+):(\d+(?:\.\d+)?)", time_str)
    if match:
        minutes, seconds = match.groups()
        return int(minutes) * 60 + float(seconds)

    # Try plain seconds
    try:
        return float(time_str)
    except ValueError as e:
        raise ValueError(f"Invalid time format: {time_str}") from e


def parse_ffmpeg_progress(line: str) -> float | None:
    """Parse ffmpeg progress output to extract current time.

    Handles both stderr progress format and -progress pipe format.

    stderr format:
        frame=  100 fps= 50 q=23.0 size=    1024kB time=00:00:04.00 ...

    -progress format:
        out_time_ms=4000000
        out_time=00:00:04.000000

    Args:
        line: A line from ffmpeg output

    Returns:
        Current position in seconds, or None if not a progress line
    """
    # Try -progress format (out_time_ms in microseconds)
    match = re.search(r"out_time_ms=(-?\d+)", line)
    if match:
        microseconds = int(match.group(1))
        # Negative values can occur at start, treat as 0
        if microseconds < 0:
            return 0.0
        return microseconds / 1_000_000

    # Try -progress format (out_time)
    match = re.search(r"out_time=(\d+:\d+:\d+\.\d+)", line)
    if match:
        return parse_time_to_seconds(match.group(1))

    # Try stderr format (time=HH:MM:SS.ms)
    match = re.search(r"time=(\d+:\d+:\d+\.\d+)", line)
    if match:
        return parse_time_to_seconds(match.group(1))

    # Try stderr format with simpler time (time=SS.ms)
    match = re.search(r"time=(\d+\.\d+)", line)
    if match:
        return float(match.group(1))

    return None


async def get_audio_codecs(file_path: Path) -> list[str]:
    """Get the audio codec names for all audio streams in a file.

    Args:
        file_path: Path to the video file

    Returns:
        List of codec names (e.g., ["aac", "dts", "truehd"])

    Raises:
        ProbeError: If ffprobe fails
    """
    data = await _run_ffprobe(file_path, ["-show_streams", "-select_streams", "a"])
    streams = data.get("streams", [])

    codecs = []
    for i, stream in enumerate(streams):
        codec = stream.get("codec_name", "").lower()
        if codec:
            codecs.append(codec)
        else:
            logger.warning("Audio stream %d missing codec_name, skipping", i)

    return codecs


def all_audio_is_aac(codecs: list[str]) -> bool:
    """Check if all audio streams are AAC.

    Args:
        codecs: List of audio codec names

    Returns:
        True if all streams are AAC (or no audio streams), False otherwise
    """
    if not codecs:
        return True
    return all(codec == "aac" for codec in codecs)
