"""Tests for state management module."""

import pytest

from transcode_client.state import ClientState, StateManager


class TestStateManager:
    """Tests for StateManager class."""

    def test_initial_state(self, state_manager: StateManager) -> None:
        """Test that initial state is IDLE."""
        assert state_manager.state == ClientState.IDLE
        assert state_manager.current_job_id is None
        assert state_manager.current_filename is None
        assert state_manager.progress_percent == 0.0
        assert not state_manager.is_busy

    @pytest.mark.asyncio
    async def test_start_job(self, state_manager: StateManager) -> None:
        """Test starting a job transitions to DOWNLOADING."""
        result = await state_manager.start_job(
            job_id="test-123",
            filename="test.mkv",
            original_path="/path/to/test.mkv",
        )

        assert result is True
        assert state_manager.state == ClientState.DOWNLOADING
        assert state_manager.current_job_id == "test-123"
        assert state_manager.current_filename == "test.mkv"
        assert state_manager.is_busy

    @pytest.mark.asyncio
    async def test_start_job_while_busy(self, state_manager: StateManager) -> None:
        """Test that starting a job while busy returns False."""
        # Start first job
        await state_manager.start_job("job-1", "file1.mkv", "/path/file1.mkv")

        # Try to start second job
        result = await state_manager.start_job("job-2", "file2.mkv", "/path/file2.mkv")

        assert result is False
        assert state_manager.current_job_id == "job-1"

    @pytest.mark.asyncio
    async def test_set_state(self, state_manager: StateManager) -> None:
        """Test state transitions."""
        await state_manager.start_job("test", "test.mkv", "/path")

        await state_manager.set_state(ClientState.TRANSCODING)
        assert state_manager.state == ClientState.TRANSCODING

        await state_manager.set_state(ClientState.UPLOADING)
        assert state_manager.state == ClientState.UPLOADING

        await state_manager.set_state(ClientState.NOTIFYING)
        assert state_manager.state == ClientState.NOTIFYING

    @pytest.mark.asyncio
    async def test_update_progress(self, state_manager: StateManager) -> None:
        """Test progress update."""
        await state_manager.start_job("test", "test.mkv", "/path")

        await state_manager.update_progress(50.0)
        assert state_manager.progress_percent == 50.0

        await state_manager.update_progress(75.5)
        assert state_manager.progress_percent == 75.5

    @pytest.mark.asyncio
    async def test_progress_clamped(self, state_manager: StateManager) -> None:
        """Test that progress is clamped between 0 and 100."""
        await state_manager.start_job("test", "test.mkv", "/path")

        await state_manager.update_progress(-10.0)
        assert state_manager.progress_percent == 0.0

        await state_manager.update_progress(150.0)
        assert state_manager.progress_percent == 100.0

    @pytest.mark.asyncio
    async def test_finish_job(self, state_manager: StateManager) -> None:
        """Test finishing a job returns to IDLE."""
        await state_manager.start_job("test", "test.mkv", "/path")
        await state_manager.update_progress(50.0)

        await state_manager.finish_job()

        assert state_manager.state == ClientState.IDLE
        assert state_manager.current_job_id is None
        assert state_manager.current_filename is None
        assert state_manager.progress_percent == 0.0
        assert not state_manager.is_busy

    @pytest.mark.asyncio
    async def test_get_status(self, state_manager: StateManager) -> None:
        """Test getting status as dictionary."""
        await state_manager.start_job("test-123", "test.mkv", "/path")
        await state_manager.set_state(ClientState.TRANSCODING)
        await state_manager.update_progress(42.5)

        status = state_manager.get_status()

        assert status["state"] == "transcoding"
        assert status["current_job_id"] == "test-123"
        assert status["current_filename"] == "test.mkv"
        assert status["progress_percent"] == 42.5
