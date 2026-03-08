"""Tests for main module."""

import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI


class TestVerifyGpuSupport:
    """Tests for GPU verification."""

    @pytest.mark.asyncio
    async def test_verify_gpu_support_all_available(self) -> None:
        """Test GPU verification when both checks pass."""
        from transcode_client.main import verify_gpu_support

        with (
            patch("transcode_client.main.check_nvidia_gpu", AsyncMock(return_value=True)),
            patch("transcode_client.main.check_nvenc_available", AsyncMock(return_value=True)),
        ):
            result = await verify_gpu_support()
            assert result is True

    @pytest.mark.asyncio
    async def test_verify_gpu_support_no_gpu(self) -> None:
        """Test GPU verification when nvidia-smi fails."""
        from transcode_client.main import verify_gpu_support

        with (
            patch("transcode_client.main.check_nvidia_gpu", AsyncMock(return_value=False)),
            patch("transcode_client.main.check_nvenc_available", AsyncMock(return_value=True)),
        ):
            result = await verify_gpu_support()
            assert result is False

    @pytest.mark.asyncio
    async def test_verify_gpu_support_no_nvenc(self) -> None:
        """Test GPU verification when nvenc not available."""
        from transcode_client.main import verify_gpu_support

        with (
            patch("transcode_client.main.check_nvidia_gpu", AsyncMock(return_value=True)),
            patch("transcode_client.main.check_nvenc_available", AsyncMock(return_value=False)),
        ):
            result = await verify_gpu_support()
            assert result is False


class TestCreateApp:
    """Tests for app creation."""

    def test_create_app_returns_fastapi(self) -> None:
        """Test that create_app returns a FastAPI instance."""
        from transcode_client.main import create_app

        app = create_app()
        assert isinstance(app, FastAPI)
        assert app.title == "Transcode Client"


class TestLifespan:
    """Tests for application lifespan."""

    @pytest.mark.asyncio
    async def test_lifespan_startup_success(self, tmp_path: Path) -> None:
        """Test successful lifespan startup."""
        from transcode_client.main import lifespan

        # Create config file
        config_data = {
            "server_url": "http://example:8764",
            "ssh_host": "example",
            "ssh_port": 22,
            "ssh_user": "user",
            "ssh_key_path": None,
            "outbox_remote_path": "/data/outbox",
            "inbox_remote_path": "/data/inbox",
            "work_dir": str(tmp_path / "workdir"),
            "ffmpeg_quality": 18,
            "listen_host": "0.0.0.0",
            "listen_port": 8765,
            "progress_report_interval_seconds": 60,
            "log_level": "DEBUG",
            "log_dir": str(tmp_path / "logs"),
            "log_retention_days": 3,
        }
        config_path = tmp_path / "config.json"
        with open(config_path, "w") as f:
            json.dump(config_data, f)

        mock_app = MagicMock()

        with (
            patch.dict(os.environ, {"CONFIG_PATH": str(config_path)}),
            patch("transcode_client.main.verify_gpu_support", AsyncMock(return_value=True)),
        ):
            async with lifespan(mock_app):
                # App should be running here
                pass
            # Cleanup happens after context

    @pytest.mark.asyncio
    async def test_lifespan_config_not_found(self, tmp_path: Path) -> None:
        """Test lifespan startup with missing config."""
        from transcode_client.main import lifespan

        mock_app = MagicMock()

        with (
            patch.dict(os.environ, {"CONFIG_PATH": str(tmp_path / "nonexistent.json")}),
            pytest.raises(FileNotFoundError),
        ):
            async with lifespan(mock_app):
                pass

    @pytest.mark.asyncio
    async def test_lifespan_invalid_config(self, tmp_path: Path) -> None:
        """Test lifespan startup with invalid config."""
        from transcode_client.main import lifespan

        # Create invalid config file
        config_path = tmp_path / "config.json"
        with open(config_path, "w") as f:
            f.write("{invalid json")

        mock_app = MagicMock()

        with (
            patch.dict(os.environ, {"CONFIG_PATH": str(config_path)}),
            pytest.raises(json.JSONDecodeError),
        ):
            async with lifespan(mock_app):
                pass


class TestMain:
    """Tests for main entry point."""

    def test_main_with_config(self, tmp_path: Path) -> None:
        """Test main function loads config and runs uvicorn."""
        config_data = {
            "server_url": "http://example:8764",
            "ssh_host": "example",
            "ssh_port": 22,
            "ssh_user": "user",
            "ssh_key_path": None,
            "outbox_remote_path": "/data/outbox",
            "inbox_remote_path": "/data/inbox",
            "work_dir": str(tmp_path / "workdir"),
            "ffmpeg_quality": 18,
            "listen_host": "0.0.0.0",
            "listen_port": 9999,
            "progress_report_interval_seconds": 60,
            "log_level": "DEBUG",
            "log_dir": str(tmp_path / "logs"),
            "log_retention_days": 3,
        }
        config_path = tmp_path / "config.json"
        with open(config_path, "w") as f:
            json.dump(config_data, f)

        mock_uvicorn = MagicMock()

        with (
            patch.dict(os.environ, {"CONFIG_PATH": str(config_path)}),
            patch("transcode_client.main.uvicorn", mock_uvicorn),
        ):
            from transcode_client.main import main

            main()

            mock_uvicorn.run.assert_called_once_with(
                "transcode_client.main:app",
                host="0.0.0.0",
                port=9999,
                log_level="debug",
            )

    def test_main_without_config_uses_defaults(self, tmp_path: Path) -> None:
        """Test main function uses defaults when config fails."""
        mock_uvicorn = MagicMock()

        with (
            patch.dict(os.environ, {"CONFIG_PATH": str(tmp_path / "nonexistent.json")}),
            patch("transcode_client.main.uvicorn", mock_uvicorn),
        ):
            from transcode_client.main import main

            main()

            mock_uvicorn.run.assert_called_once_with(
                "transcode_client.main:app",
                host="0.0.0.0",
                port=8765,
                log_level="info",
            )
