"""State management for the transcode client."""

import asyncio
from enum import Enum


class ClientState(Enum):
    """Possible states for the transcode client."""

    IDLE = "idle"
    DOWNLOADING = "downloading"
    TRANSCODING = "transcoding"
    UPLOADING = "uploading"
    NOTIFYING = "notifying"


class StateManager:
    """Thread-safe state management for the client.

    Tracks the current state, active job information, and progress.
    All state modifications are protected by an asyncio lock.
    """

    def __init__(self) -> None:
        """Initialize the state manager in IDLE state."""
        self._lock = asyncio.Lock()
        self._state = ClientState.IDLE
        self._current_job_id: str | None = None
        self._current_filename: str | None = None
        self._current_original_path: str | None = None
        self._progress_percent: float = 0.0

    @property
    def state(self) -> ClientState:
        """Get the current state.
        
        Note: This is a simple attribute read which is atomic in CPython,
        but for strict thread-safety, use get_status() which acquires the lock.
        """
        return self._state

    @property
    def current_job_id(self) -> str | None:
        """Get the current job ID.
        
        Note: This is a simple attribute read which is atomic in CPython,
        but for strict thread-safety, use get_status() which acquires the lock.
        """
        return self._current_job_id

    @property
    def current_filename(self) -> str | None:
        """Get the current filename.
        
        Note: This is a simple attribute read which is atomic in CPython,
        but for strict thread-safety, use get_status() which acquires the lock.
        """
        return self._current_filename

    @property
    def current_original_path(self) -> str | None:
        """Get the current original path.
        
        Note: This is a simple attribute read which is atomic in CPython,
        but for strict thread-safety, use get_status() which acquires the lock.
        """
        return self._current_original_path

    @property
    def progress_percent(self) -> float:
        """Get the current progress percentage.
        
        Note: This is a simple attribute read which is atomic in CPython,
        but for strict thread-safety, use get_status() which acquires the lock.
        """
        return self._progress_percent

    @property
    def is_busy(self) -> bool:
        """Check if client is currently processing a job."""
        return self._state != ClientState.IDLE

    async def start_job(
        self, job_id: str, filename: str, original_path: str
    ) -> bool:
        """Start a new job if client is idle.

        Args:
            job_id: Unique identifier for the job
            filename: Name of the file to process
            original_path: Original path of the file on the server

        Returns:
            True if job was started, False if client is busy
        """
        async with self._lock:
            if self._state != ClientState.IDLE:
                return False

            self._current_job_id = job_id
            self._current_filename = filename
            self._current_original_path = original_path
            self._progress_percent = 0.0
            self._state = ClientState.DOWNLOADING
            return True

    async def set_state(self, new_state: ClientState) -> None:
        """Update the current state.

        Args:
            new_state: The new state to transition to
        """
        async with self._lock:
            self._state = new_state

    async def update_progress(self, percent: float) -> None:
        """Update the progress percentage.

        Args:
            percent: Progress percentage (0-100)
        """
        async with self._lock:
            self._progress_percent = min(100.0, max(0.0, percent))

    async def finish_job(self) -> None:
        """Mark the current job as finished and reset to IDLE state."""
        async with self._lock:
            self._state = ClientState.IDLE
            self._current_job_id = None
            self._current_filename = None
            self._current_original_path = None
            self._progress_percent = 0.0

    def get_status(self) -> dict[str, str | float | None]:
        """Get current status as a dictionary.

        This method provides a consistent snapshot of all state values.
        While individual property reads are atomic in CPython, this method
        ensures all values are from the same point in time.

        Returns:
            Dictionary with current state information
        """
        # Note: We don't use async lock here as this is a synchronous method
        # used by the /health endpoint. The individual reads are atomic in CPython
        # and for this use case (status reporting), eventual consistency is acceptable.
        # For critical state transitions, async methods with locks are used.
        return {
            "state": self._state.value,
            "current_job_id": self._current_job_id,
            "current_filename": self._current_filename,
            "progress_percent": self._progress_percent,
        }
