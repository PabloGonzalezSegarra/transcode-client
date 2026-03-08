"""Tests for transcoding module."""

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from transcode_client.probe import (
    ProbeError,
    all_audio_is_aac,
    get_audio_codecs,
    get_duration,
    parse_ffmpeg_progress,
    parse_time_to_seconds,
)
from transcode_client.transcode import (
    DEFAULT_AAC_AUDIO_BITRATE,
    TranscodeCancelledError,
    TranscodeError,
    Transcoder,
    TranscodeTimeoutError,
    check_nvenc_available,
    check_nvidia_gpu,
)


class TestTimeParser:
    """Tests for time parsing functions."""

    def test_parse_hhmmss(self) -> None:
        """Test parsing HH:MM:SS.ms format."""
        assert parse_time_to_seconds("00:01:30.50") == 90.5
        assert parse_time_to_seconds("01:00:00.00") == 3600.0
        assert parse_time_to_seconds("00:00:10.25") == 10.25
        assert parse_time_to_seconds("02:30:45.123") == 9045.123

    def test_parse_mmss(self) -> None:
        """Test parsing MM:SS.ms format."""
        assert parse_time_to_seconds("01:30.50") == 90.5
        assert parse_time_to_seconds("10:00.00") == 600.0

    def test_parse_seconds(self) -> None:
        """Test parsing plain seconds."""
        assert parse_time_to_seconds("90.5") == 90.5
        assert parse_time_to_seconds("3600") == 3600.0

    def test_parse_invalid(self) -> None:
        """Test parsing invalid format."""
        with pytest.raises(ValueError, match="Invalid time format"):
            parse_time_to_seconds("invalid")


class TestProgressParser:
    """Tests for ffmpeg progress parsing."""

    def test_parse_progress_stdout(self) -> None:
        """Test parsing -progress pipe:1 output (out_time_ms)."""
        line = "out_time_ms=4000000"
        result = parse_ffmpeg_progress(line)
        assert result == 4.0

    def test_parse_progress_out_time(self) -> None:
        """Test parsing -progress pipe:1 output (out_time)."""
        line = "out_time=00:01:30.500000"
        result = parse_ffmpeg_progress(line)
        assert result == 90.5

    def test_parse_stderr_format(self) -> None:
        """Test parsing stderr progress format."""
        line = "frame=  100 fps= 50 q=23.0 size=    1024kB time=00:00:04.00 bitrate=2097.2kbits/s"
        result = parse_ffmpeg_progress(line)
        assert result == 4.0

    def test_parse_simple_time(self) -> None:
        """Test parsing simple time format."""
        line = "frame=10 time=10.5 bitrate=100"
        result = parse_ffmpeg_progress(line)
        assert result == 10.5

    def test_parse_non_progress_line(self) -> None:
        """Test parsing non-progress line returns None."""
        line = "Stream #0:0: Video: h264, 1920x1080"
        result = parse_ffmpeg_progress(line)
        assert result is None


class TestGetAudioCodecs:
    """Tests for audio codec detection."""

    @pytest.mark.asyncio
    async def test_get_audio_codecs_success(self, tmp_path: Path) -> None:
        """Test successful audio codec extraction."""
        test_file = tmp_path / "test.mkv"
        test_file.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.communicate = AsyncMock(
            return_value=(
                b'{"streams": [{"codec_name": "aac"}, {"codec_name": "dts"}]}',
                b"",
            )
        )

        with patch("asyncio.create_subprocess_exec", return_value=mock_process):
            codecs = await get_audio_codecs(test_file)
            assert codecs == ["aac", "dts"]

    @pytest.mark.asyncio
    async def test_get_audio_codecs_single_aac(self, tmp_path: Path) -> None:
        """Test file with only AAC audio."""
        test_file = tmp_path / "test.mkv"
        test_file.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.communicate = AsyncMock(
            return_value=(b'{"streams": [{"codec_name": "aac"}]}', b"")
        )

        with patch("asyncio.create_subprocess_exec", return_value=mock_process):
            codecs = await get_audio_codecs(test_file)
            assert codecs == ["aac"]

    @pytest.mark.asyncio
    async def test_get_audio_codecs_no_audio(self, tmp_path: Path) -> None:
        """Test file with no audio streams."""
        test_file = tmp_path / "test.mkv"
        test_file.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.communicate = AsyncMock(return_value=(b'{"streams": []}', b""))

        with patch("asyncio.create_subprocess_exec", return_value=mock_process):
            codecs = await get_audio_codecs(test_file)
            assert codecs == []

    @pytest.mark.asyncio
    async def test_get_audio_codecs_file_not_found(self, tmp_path: Path) -> None:
        """Test audio codec extraction with non-existent file."""
        with pytest.raises(ProbeError, match="File not found"):
            await get_audio_codecs(tmp_path / "nonexistent.mkv")

    @pytest.mark.asyncio
    async def test_get_audio_codecs_ffprobe_error(self, tmp_path: Path) -> None:
        """Test handling ffprobe error."""
        test_file = tmp_path / "test.mkv"
        test_file.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 1
        mock_process.communicate = AsyncMock(return_value=(b"", b"Error message"))

        with (
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
            pytest.raises(ProbeError, match="ffprobe failed"),
        ):
            await get_audio_codecs(test_file)


class TestAllAudioIsAac:
    """Tests for all_audio_is_aac helper function."""

    def test_all_aac(self) -> None:
        """Test when all streams are AAC."""
        assert all_audio_is_aac(["aac"]) is True
        assert all_audio_is_aac(["aac", "aac"]) is True

    def test_mixed_codecs(self) -> None:
        """Test when codecs are mixed."""
        assert all_audio_is_aac(["aac", "dts"]) is False
        assert all_audio_is_aac(["truehd", "aac"]) is False

    def test_no_aac(self) -> None:
        """Test when no AAC streams."""
        assert all_audio_is_aac(["dts"]) is False
        assert all_audio_is_aac(["truehd", "dts"]) is False

    def test_empty_list(self) -> None:
        """Test with empty list (no audio)."""
        assert all_audio_is_aac([]) is True


class TestGetDuration:
    """Tests for ffprobe duration extraction."""

    @pytest.mark.asyncio
    async def test_get_duration_success(self, tmp_path: Path) -> None:
        """Test successful duration extraction."""
        test_file = tmp_path / "test.mkv"
        test_file.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.communicate = AsyncMock(
            return_value=(b'{"format": {"duration": "120.5"}}', b"")
        )

        with patch("asyncio.create_subprocess_exec", return_value=mock_process):
            duration = await get_duration(test_file)
            assert duration == 120.5

    @pytest.mark.asyncio
    async def test_get_duration_file_not_found(self, tmp_path: Path) -> None:
        """Test duration extraction with non-existent file."""
        with pytest.raises(ProbeError, match="File not found"):
            await get_duration(tmp_path / "nonexistent.mkv")

    @pytest.mark.asyncio
    async def test_get_duration_ffprobe_error(self, tmp_path: Path) -> None:
        """Test handling ffprobe error."""
        test_file = tmp_path / "test.mkv"
        test_file.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 1
        mock_process.communicate = AsyncMock(return_value=(b"", b"Error message"))

        with (
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
            pytest.raises(ProbeError, match="ffprobe failed"),
        ):
            await get_duration(test_file)


class TestTranscoder:
    """Tests for Transcoder class."""

    def test_init(self) -> None:
        """Test Transcoder initialization."""
        transcoder = Transcoder(quality=20)
        assert transcoder.quality == 20

    def test_init_default_quality(self) -> None:
        """Test Transcoder with default quality."""
        transcoder = Transcoder()
        assert transcoder.quality == 18

    def test_build_command(self, tmp_path: Path) -> None:
        """Test ffmpeg command building."""
        transcoder = Transcoder(quality=18)
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        cmd = transcoder._build_command(input_path, output_path)

        assert cmd[0] == "ffmpeg"
        assert "-i" in cmd
        assert str(input_path) in cmd
        assert "-c:v" in cmd
        assert "h264_nvenc" in cmd
        assert "-cq" in cmd
        assert "18" in cmd
        assert "-progress" in cmd
        assert "pipe:1" in cmd
        assert "-y" in cmd
        assert str(output_path) in cmd

    def test_build_command_encode_audio(self, tmp_path: Path) -> None:
        """Test ffmpeg command with audio encoding (non-AAC source)."""
        transcoder = Transcoder(quality=18)
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        cmd = transcoder._build_command(input_path, output_path, copy_audio=False)

        assert "-c:a" in cmd
        assert "aac" in cmd
        assert "-b:a" in cmd
        assert DEFAULT_AAC_AUDIO_BITRATE in cmd

    def test_build_command_copy_audio(self, tmp_path: Path) -> None:
        """Test ffmpeg command with audio copy (AAC source)."""
        transcoder = Transcoder(quality=18)
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        cmd = transcoder._build_command(input_path, output_path, copy_audio=True)

        # Find the audio codec setting
        audio_idx = cmd.index("-c:a")
        assert cmd[audio_idx + 1] == "copy"
        # Should NOT have bitrate setting when copying
        assert "-b:a" not in cmd

    @pytest.mark.asyncio
    async def test_transcode_input_not_found(self, tmp_path: Path) -> None:
        """Test transcode with non-existent input file."""
        transcoder = Transcoder()
        input_path = tmp_path / "nonexistent.mkv"
        output_path = tmp_path / "output.mkv"

        with pytest.raises(TranscodeError, match="Input file not found"):
            await transcoder.transcode(input_path, output_path)

    @pytest.mark.asyncio
    async def test_transcode_success(self, tmp_path: Path) -> None:
        """Test successful transcode."""
        transcoder = Transcoder()
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        # Create fake input file
        input_path.write_bytes(b"fake video content")

        # Mock ffprobe for duration and audio codecs
        mock_duration = AsyncMock(return_value=120.0)
        mock_audio_codecs = AsyncMock(return_value=["aac"])

        # Mock ffmpeg process
        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.stdout = AsyncMock()
        mock_process.stderr = AsyncMock()

        # Simulate progress output
        progress_lines = [
            b"out_time_ms=30000000\n",
            b"out_time_ms=60000000\n",
            b"out_time_ms=90000000\n",
            b"out_time_ms=120000000\n",
            b"",  # End of output
        ]
        mock_process.stdout.readline = AsyncMock(side_effect=progress_lines)
        mock_process.stderr.read = AsyncMock(return_value=b"")
        mock_process.wait = AsyncMock()

        # Create output file when process "completes"
        def create_output() -> None:
            output_path.write_bytes(b"transcoded video content")

        mock_process.wait.side_effect = create_output

        progress_values: list[float] = []

        async def on_progress(percent: float) -> None:
            progress_values.append(percent)

        with (
            patch("transcode_client.transcode.get_duration", mock_duration),
            patch("transcode_client.transcode.get_audio_codecs", mock_audio_codecs),
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
        ):
            await transcoder.transcode(input_path, output_path, on_progress)

        assert len(progress_values) > 0
        assert 100.0 in progress_values

    @pytest.mark.asyncio
    async def test_transcode_ffmpeg_error(self, tmp_path: Path) -> None:
        """Test handling ffmpeg failure."""
        transcoder = Transcoder()
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        input_path.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 1
        mock_process.stdout = AsyncMock()
        mock_process.stdout.readline = AsyncMock(return_value=b"")
        mock_process.stderr = AsyncMock()
        mock_process.stderr.read = AsyncMock(return_value=b"Error: GPU not available")
        mock_process.wait = AsyncMock()

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=120.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
            pytest.raises(TranscodeError, match="ffmpeg failed"),
        ):
            await transcoder.transcode(input_path, output_path)


class TestGPUChecks:
    """Tests for GPU availability checks."""

    @pytest.mark.asyncio
    async def test_check_nvidia_gpu_available(self) -> None:
        """Test nvidia-smi check when available."""
        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.communicate = AsyncMock(return_value=(b"", b""))

        with patch("asyncio.create_subprocess_exec", return_value=mock_process):
            result = await check_nvidia_gpu()
            assert result is True

    @pytest.mark.asyncio
    async def test_check_nvidia_gpu_not_available(self) -> None:
        """Test nvidia-smi check when not available."""
        mock_process = AsyncMock()
        mock_process.returncode = 1
        mock_process.communicate = AsyncMock(return_value=(b"", b""))

        with patch("asyncio.create_subprocess_exec", return_value=mock_process):
            result = await check_nvidia_gpu()
            assert result is False

    @pytest.mark.asyncio
    async def test_check_nvidia_gpu_not_found(self) -> None:
        """Test nvidia-smi check when command not found."""
        with patch(
            "asyncio.create_subprocess_exec", side_effect=FileNotFoundError()
        ):
            result = await check_nvidia_gpu()
            assert result is False

    @pytest.mark.asyncio
    async def test_check_nvenc_available(self) -> None:
        """Test nvenc encoder check when available."""
        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.communicate = AsyncMock(
            return_value=(b"V..... h264_nvenc NVIDIA NVENC H.264 encoder", b"")
        )

        with patch("asyncio.create_subprocess_exec", return_value=mock_process):
            result = await check_nvenc_available()
            assert result is True

    @pytest.mark.asyncio
    async def test_check_nvenc_not_available(self) -> None:
        """Test nvenc encoder check when not available."""
        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.communicate = AsyncMock(
            return_value=(b"V..... libx264 libx264 H.264 / AVC / MPEG-4 AVC", b"")
        )

        with patch("asyncio.create_subprocess_exec", return_value=mock_process):
            result = await check_nvenc_available()
            assert result is False

    @pytest.mark.asyncio
    async def test_check_nvenc_ffmpeg_not_found(self) -> None:
        """Test nvenc check when ffmpeg not found."""
        with patch("asyncio.create_subprocess_exec", side_effect=FileNotFoundError()):
            result = await check_nvenc_available()
            assert result is False


class TestTranscoderCancel:
    """Tests for Transcoder cancellation."""

    @pytest.mark.asyncio
    async def test_cancel_no_process(self) -> None:
        """Test cancel when no process is running."""
        transcoder = Transcoder()
        # Should not raise even with no process
        await transcoder.cancel()
        assert transcoder._cancelled is True

    @pytest.mark.asyncio
    async def test_cancel_terminates_process(self) -> None:
        """Test cancel terminates running process."""
        transcoder = Transcoder()

        mock_process = AsyncMock()
        mock_process.terminate = AsyncMock()
        mock_process.wait = AsyncMock()

        transcoder._process = mock_process

        await transcoder.cancel()

        mock_process.terminate.assert_called_once()
        assert transcoder._cancelled is True

    @pytest.mark.asyncio
    async def test_cancel_kills_if_not_terminated(self) -> None:
        """Test cancel kills process if terminate times out."""

        transcoder = Transcoder()

        mock_process = AsyncMock()
        mock_process.terminate = AsyncMock()
        mock_process.kill = AsyncMock()
        # Simulate wait timing out
        mock_process.wait = AsyncMock(side_effect=TimeoutError())

        transcoder._process = mock_process

        await transcoder.cancel()

        mock_process.terminate.assert_called_once()
        mock_process.kill.assert_called_once()

    @pytest.mark.asyncio
    async def test_cancel_handles_process_lookup_error(self) -> None:
        """Test cancel handles ProcessLookupError."""
        transcoder = Transcoder()

        mock_process = AsyncMock()
        mock_process.terminate = AsyncMock(side_effect=ProcessLookupError())

        transcoder._process = mock_process

        # Should not raise
        await transcoder.cancel()

    @pytest.mark.asyncio
    async def test_transcode_cancelled_during_loop(self, tmp_path: Path) -> None:
        """Test transcode is cancelled during progress loop."""
        transcoder = Transcoder()
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        input_path.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.stdout = AsyncMock()
        mock_process.stderr = AsyncMock()

        # Set cancelled flag on first readline
        async def readline_side_effect() -> bytes:
            transcoder._cancelled = True
            return b"out_time_ms=1000000\n"

        mock_process.stdout.readline = AsyncMock(side_effect=readline_side_effect)
        mock_process.stderr.read = AsyncMock(return_value=b"")
        mock_process.wait = AsyncMock()

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=120.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
            pytest.raises(TranscodeCancelledError, match="cancelled"),
        ):
            await transcoder.transcode(input_path, output_path)

    @pytest.mark.asyncio
    async def test_transcode_cancelled_after_loop(self, tmp_path: Path) -> None:
        """Test transcode cancelled after main loop completes."""
        transcoder = Transcoder()
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        input_path.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.stdout = AsyncMock()
        mock_process.stderr = AsyncMock()

        # Return empty to exit loop
        mock_process.stdout.readline = AsyncMock(return_value=b"")
        mock_process.stderr.read = AsyncMock(return_value=b"")

        # Set cancelled when wait is called
        def set_cancelled() -> None:
            transcoder._cancelled = True

        mock_process.wait = AsyncMock(side_effect=set_cancelled)

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=120.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
            pytest.raises(TranscodeCancelledError, match="cancelled"),
        ):
            await transcoder.transcode(input_path, output_path)


class TestTranscoderTimeout:
    """Tests for Transcoder timeout handling."""

    @pytest.mark.asyncio
    async def test_transcode_timeout(self, tmp_path: Path) -> None:
        """Test transcode times out when no progress."""

        transcoder = Transcoder(timeout=1)  # 1 second timeout
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        input_path.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.stdout = AsyncMock()
        mock_process.stderr = AsyncMock()
        mock_process.terminate = AsyncMock()
        mock_process.wait = AsyncMock()

        # Simulate readline timeout
        call_count = 0

        async def readline_with_timeout() -> bytes:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # First call returns progress
                return b"out_time_ms=1000000\n"
            # Subsequent calls timeout
            raise TimeoutError()

        mock_process.stdout.readline = AsyncMock(side_effect=readline_with_timeout)
        mock_process.stderr.read = AsyncMock(return_value=b"")

        # Mock time so timeout is triggered
        time_values = [0.0, 0.5, 0.5, 10.0]  # Second timeout check exceeds 1s
        time_index = [0]

        def mock_get_time() -> float:
            result = time_values[min(time_index[0], len(time_values) - 1)]
            time_index[0] += 1
            return result

        mock_loop = AsyncMock()
        mock_loop.time = mock_get_time

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=120.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
            patch("asyncio.get_event_loop", return_value=mock_loop),
            pytest.raises(TranscodeTimeoutError, match="No progress"),
        ):
            await transcoder.transcode(input_path, output_path)


class TestTranscoderTerminateAndCleanup:
    """Tests for _terminate_process and _cleanup_partial_file."""

    @pytest.mark.asyncio
    async def test_terminate_process_success(self) -> None:
        """Test _terminate_process terminates gracefully."""
        transcoder = Transcoder()

        mock_process = AsyncMock()
        mock_process.terminate = AsyncMock()
        mock_process.wait = AsyncMock()

        transcoder._process = mock_process

        await transcoder._terminate_process()

        mock_process.terminate.assert_called_once()
        mock_process.wait.assert_called_once()

    @pytest.mark.asyncio
    async def test_terminate_process_kills_on_timeout(self) -> None:
        """Test _terminate_process kills on wait timeout."""

        transcoder = Transcoder()

        mock_process = AsyncMock()
        mock_process.terminate = AsyncMock()
        mock_process.kill = AsyncMock()
        mock_process.wait = AsyncMock(side_effect=TimeoutError())

        transcoder._process = mock_process

        await transcoder._terminate_process()

        mock_process.terminate.assert_called_once()
        mock_process.kill.assert_called_once()

    @pytest.mark.asyncio
    async def test_terminate_process_handles_process_lookup_error(self) -> None:
        """Test _terminate_process handles ProcessLookupError."""
        transcoder = Transcoder()

        mock_process = AsyncMock()
        mock_process.terminate = AsyncMock(side_effect=ProcessLookupError())

        transcoder._process = mock_process

        # Should not raise
        await transcoder._terminate_process()

    @pytest.mark.asyncio
    async def test_terminate_process_no_process(self) -> None:
        """Test _terminate_process with no process."""
        transcoder = Transcoder()

        # Should not raise
        await transcoder._terminate_process()

    def test_cleanup_partial_file_exists(self, tmp_path: Path) -> None:
        """Test _cleanup_partial_file removes existing file."""
        transcoder = Transcoder()

        partial_file = tmp_path / "partial.mkv"
        partial_file.write_bytes(b"partial content")
        assert partial_file.exists()

        transcoder._cleanup_partial_file(partial_file)

        assert not partial_file.exists()

    def test_cleanup_partial_file_not_exists(self, tmp_path: Path) -> None:
        """Test _cleanup_partial_file with non-existent file."""
        transcoder = Transcoder()

        partial_file = tmp_path / "nonexistent.mkv"

        # Should not raise
        transcoder._cleanup_partial_file(partial_file)

    def test_cleanup_partial_file_permission_error(self, tmp_path: Path) -> None:
        """Test _cleanup_partial_file handles permission error."""
        transcoder = Transcoder()

        partial_file = tmp_path / "partial.mkv"
        partial_file.write_bytes(b"partial content")

        with patch.object(Path, "unlink", side_effect=PermissionError("Access denied")):
            # Should not raise, just log warning
            transcoder._cleanup_partial_file(partial_file)


class TestTranscoderEdgeCases:
    """Tests for edge cases in transcode method."""

    @pytest.mark.asyncio
    async def test_transcode_duration_extraction_failure(self, tmp_path: Path) -> None:
        """Test transcode continues when duration extraction fails."""
        transcoder = Transcoder()
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        input_path.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.stdout = AsyncMock()
        mock_process.stderr = AsyncMock()

        # End immediately
        mock_process.stdout.readline = AsyncMock(return_value=b"")
        mock_process.stderr.read = AsyncMock(return_value=b"")

        def create_output() -> None:
            output_path.write_bytes(b"transcoded content")

        mock_process.wait = AsyncMock(side_effect=create_output)

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(side_effect=ProbeError("probe failed"))),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
        ):
            # Should complete without raising
            await transcoder.transcode(input_path, output_path)

    @pytest.mark.asyncio
    async def test_transcode_output_not_created(self, tmp_path: Path) -> None:
        """Test error when output file not created."""
        transcoder = Transcoder()
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        input_path.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.stdout = AsyncMock()
        mock_process.stderr = AsyncMock()
        mock_process.stdout.readline = AsyncMock(return_value=b"")
        mock_process.stderr.read = AsyncMock(return_value=b"")
        mock_process.wait = AsyncMock()  # Output not created

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=120.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
            pytest.raises(TranscodeError, match="Output file was not created"),
        ):
            await transcoder.transcode(input_path, output_path)

    @pytest.mark.asyncio
    async def test_transcode_output_empty(self, tmp_path: Path) -> None:
        """Test error when output file is empty."""
        transcoder = Transcoder()
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        input_path.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.stdout = AsyncMock()
        mock_process.stderr = AsyncMock()
        mock_process.stdout.readline = AsyncMock(return_value=b"")
        mock_process.stderr.read = AsyncMock(return_value=b"")

        def create_empty_output() -> None:
            output_path.write_bytes(b"")

        mock_process.wait = AsyncMock(side_effect=create_empty_output)

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=120.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
            pytest.raises(TranscodeError, match="Output file is empty"),
        ):
            await transcoder.transcode(input_path, output_path)

    @pytest.mark.asyncio
    async def test_transcode_ffmpeg_not_found(self, tmp_path: Path) -> None:
        """Test error when ffmpeg not found."""
        transcoder = Transcoder()
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        input_path.write_bytes(b"fake video content")

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=120.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
            patch("asyncio.create_subprocess_exec", side_effect=FileNotFoundError()),
            pytest.raises(TranscodeError, match="ffmpeg not found"),
        ):
            await transcoder.transcode(input_path, output_path)

    @pytest.mark.asyncio
    async def test_transcode_progress_milestones(self, tmp_path: Path) -> None:
        """Test progress logging at 25%, 50%, 75% milestones."""
        transcoder = Transcoder()
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        input_path.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.stdout = AsyncMock()
        mock_process.stderr = AsyncMock()

        # Simulate progress at 25%, 50%, 75%, 100%
        progress_lines = [
            b"out_time_ms=30000000\n",   # 25%
            b"out_time_ms=60000000\n",   # 50%
            b"out_time_ms=90000000\n",   # 75%
            b"out_time_ms=120000000\n",  # 100%
            b"",
        ]
        mock_process.stdout.readline = AsyncMock(side_effect=progress_lines)
        mock_process.stderr.read = AsyncMock(return_value=b"")

        def create_output() -> None:
            output_path.write_bytes(b"transcoded content")

        mock_process.wait = AsyncMock(side_effect=create_output)

        progress_values: list[float] = []

        async def on_progress(percent: float) -> None:
            progress_values.append(percent)

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=120.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
        ):
            await transcoder.transcode(input_path, output_path, on_progress)

        assert 25.0 in progress_values
        assert 50.0 in progress_values
        assert 75.0 in progress_values
        assert 100.0 in progress_values

    @pytest.mark.asyncio
    async def test_transcode_stdout_none(self, tmp_path: Path) -> None:
        """Test transcode handles None stdout."""
        transcoder = Transcoder()
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        input_path.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.stdout = None  # No stdout
        mock_process.stderr = AsyncMock()
        mock_process.stderr.read = AsyncMock(return_value=b"")

        def create_output() -> None:
            output_path.write_bytes(b"transcoded content")

        mock_process.wait = AsyncMock(side_effect=create_output)

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=120.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
        ):
            await transcoder.transcode(input_path, output_path)

    @pytest.mark.asyncio
    async def test_transcode_with_timeout_no_timeout_setting(self, tmp_path: Path) -> None:
        """Test transcode with timeout disabled (timeout=0)."""

        transcoder = Transcoder(timeout=0)  # No timeout
        input_path = tmp_path / "input.mkv"
        output_path = tmp_path / "output.mkv"

        input_path.write_bytes(b"fake video content")

        mock_process = AsyncMock()
        mock_process.returncode = 0
        mock_process.stdout = AsyncMock()
        mock_process.stderr = AsyncMock()

        # Simulate readline timeout but should continue since timeout=0
        call_count = 0

        async def readline_with_timeout() -> bytes:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return b"out_time_ms=1000000\n"
            elif call_count == 2:
                raise TimeoutError()
            else:
                return b""  # End loop

        mock_process.stdout.readline = AsyncMock(side_effect=readline_with_timeout)
        mock_process.stderr.read = AsyncMock(return_value=b"")

        def create_output() -> None:
            output_path.write_bytes(b"transcoded content")

        mock_process.wait = AsyncMock(side_effect=create_output)

        with (
            patch("transcode_client.transcode.get_duration", AsyncMock(return_value=120.0)),
            patch("transcode_client.transcode.get_audio_codecs", AsyncMock(return_value=["aac"])),
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
        ):
            await transcoder.transcode(input_path, output_path)
