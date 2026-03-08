# transcode-client

GPU-accelerated video transcoding client for the remote transcoding system.

> **Note:** This project was developed with AI assistance.

## Overview

This service runs on a machine with an NVIDIA GPU and receives transcoding jobs from a transcode-server. It:

1. Receives job requests via HTTP API
2. Downloads source files via SFTP
3. Transcodes using ffmpeg with NVENC (GPU acceleration)
4. Uploads results back via SFTP
5. Reports progress and completion to the server

## Requirements

- Docker with NVIDIA Container Toolkit
- NVIDIA GPU with NVENC support
- SSH key access to the transcode-server

## Quick Start

1. Copy the example configuration:

```bash
cp config.example.json config.json
```

2. Edit `config.json` with your settings:

```json
{
  "server_url": "http://server-hostname:8764",
  "ssh_host": "server-hostname",
  "ssh_port": 22,
  "ssh_user": "transcode",
  "ssh_key_path": null,
  "outbox_remote_path": "/path/to/outbox",
  "inbox_remote_path": "/path/to/inbox",
  "work_dir": "/data/workdir",
  "ffmpeg_quality": 18,
  "listen_host": "0.0.0.0",
  "listen_port": 8765,
  "progress_report_interval_seconds": 10
}
```

3. Ensure SSH keys are set up:

```bash
# Your SSH keys should be in ~/.ssh/
# The server should have your public key in authorized_keys
ssh-copy-id transcode@server-hostname
```

4. Start the service:

```bash
docker compose up -d
```

## Configuration

| Field | Description | Default |
|-------|-------------|---------|
| `server_url` | URL of the transcode-server HTTP API | - |
| `ssh_host` | SSH host for SFTP connections | - |
| `ssh_port` | SSH port | 22 |
| `ssh_user` | SSH username | - |
| `ssh_key_path` | Path to SSH private key (null for SSH agent) | null |
| `outbox_remote_path` | Remote path to server's outbox directory | - |
| `inbox_remote_path` | Remote path to server's inbox directory | - |
| `work_dir` | Local directory for temporary files | /data/workdir |
| `ffmpeg_quality` | CQ value for h264_nvenc (lower = higher quality) | 18 |
| `listen_host` | Host to bind HTTP server | 0.0.0.0 |
| `listen_port` | Port for HTTP server | 8765 |
| `progress_report_interval_seconds` | How often to report progress to server (seconds) | 10 |
| `log_level` | Logging level (DEBUG, INFO, WARNING, ERROR) | INFO |
| `log_dir` | Directory for log files | /app/logs |
| `log_retention_days` | Number of days to retain log files | 3 |
| `transfer_timeout_seconds` | Timeout for SFTP operations in seconds | 300 |
| `transfer_retry_count` | Number of retries for failed transfers | 3 |
| `server_timeout_seconds` | Timeout for server API calls in seconds | 30 |
| `server_retry_count` | Number of retries for failed server API calls | 5 |
| `ffmpeg_timeout_seconds` | Timeout for ffmpeg operations (0 = no timeout) | 0 |

## API Endpoints

### GET /health

Returns the client status.

**Response:**
```json
{
  "status": "ok",
  "state": "idle",
  "current_job_id": null,
  "current_filename": null,
  "progress_percent": 0.0
}
```

### POST /job/start

Starts a new transcoding job.

**Request:**
```json
{
  "job_id": "uuid-string",
  "filename": "movie.mkv",
  "original_path": "/path/to/original/movie.mkv",
  "file_size": 1234567890
}
```

**Response:**
```json
{
  "accepted": true,
  "message": "Job started"
}
```

## Development

### Setup

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install with dev dependencies
pip install -e ".[dev]"
```

### Running Tests

```bash
pytest
```

### Linting and Type Checking

```bash
ruff check src tests
ruff format src tests
mypy src
```

### Running Locally (without Docker)

```bash
CONFIG_PATH=config.json python -m transcode_client.main
```

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    transcode-client                      │
│                                                         │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐  │
│  │   FastAPI   │───▶│  Job Worker │───▶│  Transcoder │  │
│  │   (HTTP)    │    │             │    │  (ffmpeg)   │  │
│  └─────────────┘    └─────────────┘    └─────────────┘  │
│         │                 │                   │         │
│         │                 ▼                   │         │
│         │          ┌─────────────┐            │         │
│         │          │    SFTP     │            │         │
│         │          │  (paramiko) │            │         │
│         │          └─────────────┘            │         │
│         │                 │                   │         │
│         ▼                 ▼                   ▼         │
│  ┌─────────────────────────────────────────────────────┐│
│  │                   State Manager                     ││
│  │  IDLE → DOWNLOADING → TRANSCODING → UPLOADING →    ││
│  │                                      NOTIFYING      ││
│  └─────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────┘
```

## Troubleshooting

### GPU not detected

- Ensure NVIDIA Container Toolkit is installed
- Verify GPU is visible: `docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi`
- Check that docker-compose.yml has the GPU reservation configured

### SFTP connection failures

- Verify SSH keys are properly mounted (`~/.ssh:/home/appuser/.ssh:ro`)
- Ensure the server has the client's public key in `authorized_keys`
- Test SSH connection manually: `ssh -i /path/to/key user@server`
- Check `ssh_host`, `ssh_port`, and `ssh_user` in config.json

### Transcoding failures

- Check that ffmpeg has NVENC support: `docker exec transcode-client ffmpeg -encoders | grep nvenc`
- Verify GPU memory is sufficient for the video being transcoded
- Review logs for ffmpeg error messages

### Server notification failures

- Verify `server_url` in config.json is correct
- Check network connectivity to the server
- The client will retry server notifications with exponential backoff

## License

GPL-3.0 - See [LICENSE](LICENSE) for details.
