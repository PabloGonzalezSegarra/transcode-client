"""Main entry point for the transcode client."""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from transcode_client.api.routes import router, set_dependencies
from transcode_client.config import Config, ensure_work_directories, load_config
from transcode_client.logging_config import LoggingConfig, setup_logging
from transcode_client.probe import set_ffprobe_timeout
from transcode_client.server import ServerClient
from transcode_client.sftp import SFTPManager
from transcode_client.state import StateManager
from transcode_client.transcode import Transcoder, check_nvenc_available, check_nvidia_gpu

# Pre-configure basic logging until config is loaded
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Global instances
_config: Config | None = None
_state: StateManager | None = None
_sftp: SFTPManager | None = None
_transcoder: Transcoder | None = None
_server_client: ServerClient | None = None
_logging_config: LoggingConfig | None = None


async def verify_gpu_support() -> bool:
    """Verify that GPU transcoding is available.

    Checks for:
    1. NVIDIA GPU accessible via nvidia-smi
    2. ffmpeg h264_nvenc encoder available

    Returns:
        True if all checks pass, False otherwise
    """
    # Check NVIDIA GPU
    gpu_available = await check_nvidia_gpu()
    if not gpu_available:
        logger.warning("NVIDIA GPU not detected (nvidia-smi failed)")
        logger.warning("GPU transcoding may not be available")

    # Check nvenc encoder
    nvenc_available = await check_nvenc_available()
    if not nvenc_available:
        logger.warning("h264_nvenc encoder not available in ffmpeg")
        logger.warning("GPU transcoding may not be available")

    return gpu_available and nvenc_available


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:  # noqa: ARG001
    """Application lifespan manager.

    Handles startup and shutdown tasks.
    """
    global _config, _state, _sftp, _transcoder, _server_client, _logging_config

    logger.info("Starting transcode-client...")

    # Load configuration
    config_path = os.environ.get("CONFIG_PATH")
    try:
        _config = load_config(config_path)
        logger.info("Configuration loaded successfully")
    except FileNotFoundError as e:
        logger.error("Configuration file not found: %s", e)
        raise
    except Exception as e:
        logger.error("Failed to load configuration: %s", e)
        raise

    # Set up proper logging from config
    _logging_config = setup_logging(
        log_dir=_config.log_dir,
        log_level=_config.log_level,
        log_retention_days=_config.log_retention_days,
        app_name="transcode-client",
    )

    # Verify GPU support (warn but don't fail)
    await verify_gpu_support()

    # Configure ffprobe timeout from config
    set_ffprobe_timeout(float(_config.ffprobe_timeout_seconds))

    # Ensure work directories exist
    try:
        ensure_work_directories(_config)
        logger.info("Work directories ready: %s", _config.work_dir)
    except Exception as e:
        logger.error("Failed to create work directories: %s", e)
        raise

    # Initialize components
    _state = StateManager()
    _sftp = SFTPManager(
        host=_config.ssh_host,
        port=_config.ssh_port,
        user=_config.ssh_user,
        key_path=_config.ssh_key_path,
        timeout=_config.transfer_timeout_seconds,
    )
    _transcoder = Transcoder(
        quality=_config.ffmpeg_quality,
        timeout=_config.ffmpeg_timeout_seconds,
        audio_bitrate=_config.audio_bitrate,
    )
    _server_client = ServerClient(
        server_url=_config.server_url,
        timeout=_config.server_timeout_seconds,
        max_retries=_config.server_retry_count,
    )

    # Set dependencies for routes
    set_dependencies(
        state=_state,
        config=_config,
        sftp=_sftp,
        transcoder=_transcoder,
        server_client=_server_client,
    )

    logger.info("Transcode-client started successfully")
    logger.info("Listening on %s:%d", _config.listen_host, _config.listen_port)

    yield

    # Shutdown
    logger.info("Shutting down transcode-client...")

    if _sftp:
        _sftp.close()

    if _server_client:
        await _server_client.close()

    # Clean up old logs on shutdown
    if _logging_config:
        _logging_config.cleanup()

    logger.info("Transcode-client stopped")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        Configured FastAPI application
    """
    app = FastAPI(
        title="Transcode Client",
        description="GPU-accelerated video transcoding client",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.include_router(router)

    return app


# Create app instance
app = create_app()


def main() -> None:
    """Main entry point for running the server."""
    # Try to load config early for port binding
    config_path = os.environ.get("CONFIG_PATH")
    try:
        config = load_config(config_path)
        host = config.listen_host
        port = config.listen_port
        log_level = config.log_level.lower()
    except Exception as e:
        # Log to stderr since logging may not be configured yet
        import sys

        print(f"Warning: Failed to load config, using defaults: {e}", file=sys.stderr)
        host = "0.0.0.0"
        port = 8765
        log_level = "info"

    uvicorn.run(
        "transcode_client.main:app",
        host=host,
        port=port,
        log_level=log_level,
    )


if __name__ == "__main__":
    main()
