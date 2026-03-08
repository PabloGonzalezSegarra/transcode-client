"""FastAPI routes for the transcode client API."""

import logging
from typing import TYPE_CHECKING

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from transcode_client.api.models import HealthResponse, JobStartRequest, JobStartResponse
from transcode_client.state import StateManager

if TYPE_CHECKING:
    from transcode_client.config import Config
    from transcode_client.server import ServerClient
    from transcode_client.sftp import SFTPManager
    from transcode_client.transcode import Transcoder

logger = logging.getLogger(__name__)

router = APIRouter()

# These will be set by the main module during app setup
_state: StateManager | None = None
_config: "Config | None" = None
_sftp: "SFTPManager | None" = None
_transcoder: "Transcoder | None" = None
_server_client: "ServerClient | None" = None


def set_dependencies(
    state: StateManager,
    config: "Config",
    sftp: "SFTPManager",
    transcoder: "Transcoder",
    server_client: "ServerClient",
) -> None:
    """Set the dependencies for route handlers.

    Called by main module during app initialization.
    """
    global _state, _config, _sftp, _transcoder, _server_client
    _state = state
    _config = config
    _sftp = sftp
    _transcoder = transcoder
    _server_client = server_client


def get_state() -> StateManager:
    """Dependency to get the state manager."""
    if _state is None:
        raise RuntimeError("State manager not initialized")
    return _state


def get_config() -> "Config":
    """Dependency to get the configuration."""
    if _config is None:
        raise RuntimeError("Config not initialized")
    return _config


def get_sftp() -> "SFTPManager":
    """Dependency to get the SFTP manager."""
    if _sftp is None:
        raise RuntimeError("SFTP manager not initialized")
    return _sftp


def get_transcoder() -> "Transcoder":
    """Dependency to get the transcoder."""
    if _transcoder is None:
        raise RuntimeError("Transcoder not initialized")
    return _transcoder


def get_server_client() -> "ServerClient":
    """Dependency to get the server client."""
    if _server_client is None:
        raise RuntimeError("Server client not initialized")
    return _server_client


@router.get("/health", response_model=HealthResponse)
async def health_check(state: StateManager = Depends(get_state)) -> HealthResponse:
    """Return the current health and status of the client.

    Returns:
        HealthResponse with current state information
    """
    status = state.get_status()
    return HealthResponse(
        status="ok",
        state=str(status["state"]),
        current_job_id=status["current_job_id"],  # type: ignore[arg-type]
        current_filename=status["current_filename"],  # type: ignore[arg-type]
        progress_percent=float(status["progress_percent"] or 0),
    )


@router.post("/job/start", response_model=JobStartResponse)
async def start_job(
    request: JobStartRequest,
    background_tasks: BackgroundTasks,
    state: StateManager = Depends(get_state),
    config: "Config" = Depends(get_config),
    sftp: "SFTPManager" = Depends(get_sftp),
    transcoder: "Transcoder" = Depends(get_transcoder),
    server_client: "ServerClient" = Depends(get_server_client),
) -> JobStartResponse:
    """Start a new transcoding job.

    The job runs in the background. Returns immediately with acceptance status.

    Args:
        request: Job start request with file metadata
        background_tasks: FastAPI background tasks handler

    Returns:
        JobStartResponse indicating whether job was accepted

    Raises:
        HTTPException: If client is busy with another job
    """
    # Try to start the job
    started = await state.start_job(
        job_id=request.job_id,
        filename=request.filename,
        original_path=request.original_path,
    )

    if not started:
        logger.warning(
            "Job %s rejected: client busy with job %s",
            request.job_id,
            state.current_job_id,
        )
        raise HTTPException(
            status_code=409,
            detail=f"Client is busy with job {state.current_job_id}",
        )

    logger.info(
        "Job %s accepted: %s (%d bytes)",
        request.job_id,
        request.filename,
        request.file_size,
    )

    # Import here to avoid circular imports
    from transcode_client.workers.job_worker import execute_job

    # Schedule job execution in background
    background_tasks.add_task(
        execute_job,
        job_id=request.job_id,
        filename=request.filename,
        original_path=request.original_path,
        file_size=request.file_size,
        config=config,
        state=state,
        sftp=sftp,
        transcoder=transcoder,
        server=server_client,
    )

    return JobStartResponse(
        accepted=True,
        message="Job started",
    )
