"""Tests for configuration module."""

import json
from pathlib import Path

import pytest

from transcode_client.config import (
    Config,
    cleanup_work_directories,
    ensure_work_directories,
    load_config,
)


class TestConfig:
    """Tests for Config class."""

    def test_config_valid(self) -> None:
        """Test creating a valid config."""
        config = Config(
            server_url="http://example-server:8764",
            ssh_host="example-server",
            ssh_user="transcode",
            outbox_remote_path="/data/outbox",
            inbox_remote_path="/data/inbox",
        )

        assert config.server_url == "http://example-server:8764"
        assert config.ssh_host == "example-server"
        assert config.ssh_port == 22  # default
        assert config.ssh_user == "transcode"
        assert config.ssh_key_path is None  # default
        assert config.ffmpeg_quality == 18  # default
        assert config.listen_port == 8765  # default
        assert config.progress_report_interval_seconds == 10  # default

    def test_config_url_validation(self) -> None:
        """Test URL validation."""
        # Valid HTTP URL
        config = Config(
            server_url="http://example.com",
            ssh_host="example.com",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
        )
        assert config.server_url == "http://example.com"

        # Valid HTTPS URL
        config = Config(
            server_url="https://example.com",
            ssh_host="example.com",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
        )
        assert config.server_url == "https://example.com"

    def test_config_url_invalid(self) -> None:
        """Test invalid URL raises error."""
        with pytest.raises(ValueError, match="must start with http"):
            Config(
                server_url="ftp://example.com",
                ssh_host="example.com",
                ssh_user="user",
                outbox_remote_path="/out",
                inbox_remote_path="/in",
            )

    def test_config_url_trailing_slash_removed(self) -> None:
        """Test trailing slash is removed from URL."""
        config = Config(
            server_url="http://example.com/",
            ssh_host="example.com",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
        )
        assert config.server_url == "http://example.com"

    def test_config_port_validation(self) -> None:
        """Test port validation."""
        # Valid port
        config = Config(
            server_url="http://example.com",
            ssh_host="example.com",
            ssh_port=2222,
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
        )
        assert config.ssh_port == 2222

        # Invalid port (too low)
        with pytest.raises(ValueError):
            Config(
                server_url="http://example.com",
                ssh_host="example.com",
                ssh_port=0,
                ssh_user="user",
                outbox_remote_path="/out",
                inbox_remote_path="/in",
            )

        # Invalid port (too high)
        with pytest.raises(ValueError):
            Config(
                server_url="http://example.com",
                ssh_host="example.com",
                ssh_port=70000,
                ssh_user="user",
                outbox_remote_path="/out",
                inbox_remote_path="/in",
            )

    def test_config_quality_validation(self) -> None:
        """Test quality parameter validation."""
        # Valid quality
        config = Config(
            server_url="http://example.com",
            ssh_host="example.com",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            ffmpeg_quality=25,
        )
        assert config.ffmpeg_quality == 25

        # Invalid quality (too high)
        with pytest.raises(ValueError):
            Config(
                server_url="http://example.com",
                ssh_host="example.com",
                ssh_user="user",
                outbox_remote_path="/out",
                inbox_remote_path="/in",
                ffmpeg_quality=52,
            )

    def test_config_work_dir_path(self, tmp_path: Path) -> None:
        """Test work_dir_path property."""
        config = Config(
            server_url="http://example.com",
            ssh_host="example.com",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
        )

        assert config.work_dir_path == tmp_path / "workdir"
        assert config.input_dir == tmp_path / "workdir" / "input"
        assert config.output_dir == tmp_path / "workdir" / "output"


class TestLoadConfig:
    """Tests for load_config function."""

    def test_load_config_success(self, tmp_path: Path) -> None:
        """Test loading config from file."""
        config_data = {
            "server_url": "http://example-server:8764",
            "ssh_host": "example-server",
            "ssh_user": "transcode",
            "outbox_remote_path": "/data/outbox",
            "inbox_remote_path": "/data/inbox",
        }

        config_file = tmp_path / "config.json"
        with open(config_file, "w") as f:
            json.dump(config_data, f)

        config = load_config(str(config_file))

        assert config.server_url == "http://example-server:8764"
        assert config.ssh_host == "example-server"

    def test_load_config_not_found(self) -> None:
        """Test loading non-existent config file."""
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.json")

    def test_load_config_invalid_json(self, tmp_path: Path) -> None:
        """Test loading invalid JSON file."""
        config_file = tmp_path / "config.json"
        config_file.write_text("not valid json")

        with pytest.raises(json.JSONDecodeError):
            load_config(str(config_file))

    def test_load_config_missing_fields(self, tmp_path: Path) -> None:
        """Test loading config with missing required fields."""
        config_data = {
            "server_url": "http://example-server:8764",
            # Missing other required fields
        }

        config_file = tmp_path / "config.json"
        with open(config_file, "w") as f:
            json.dump(config_data, f)

        with pytest.raises(ValueError):
            load_config(str(config_file))


class TestWorkDirectories:
    """Tests for work directory functions."""

    def test_ensure_work_directories(self, tmp_path: Path) -> None:
        """Test creating work directories."""
        config = Config(
            server_url="http://example.com",
            ssh_host="example.com",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
        )

        input_dir, output_dir = ensure_work_directories(config)

        assert input_dir.exists()
        assert output_dir.exists()
        assert input_dir == tmp_path / "workdir" / "input"
        assert output_dir == tmp_path / "workdir" / "output"

    def test_cleanup_work_directories(self, tmp_path: Path) -> None:
        """Test cleaning up work directories."""
        config = Config(
            server_url="http://example.com",
            ssh_host="example.com",
            ssh_user="user",
            outbox_remote_path="/out",
            inbox_remote_path="/in",
            work_dir=str(tmp_path / "workdir"),
        )

        # Create directories and files
        input_dir, output_dir = ensure_work_directories(config)
        (input_dir / "test_input.mkv").write_bytes(b"test content")
        (output_dir / "test_output.mkv").write_bytes(b"test content")

        # Verify files exist
        assert (input_dir / "test_input.mkv").exists()
        assert (output_dir / "test_output.mkv").exists()

        # Cleanup
        cleanup_work_directories(config)

        # Verify files removed but directories remain
        assert input_dir.exists()
        assert output_dir.exists()
        assert not (input_dir / "test_input.mkv").exists()
        assert not (output_dir / "test_output.mkv").exists()
