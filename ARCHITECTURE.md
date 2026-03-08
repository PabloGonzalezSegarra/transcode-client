# Remote Transcode System — Architecture

## Overview

A distributed video transcoding system where a media server offloads transcoding work to a client machine with dedicated GPU.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              MEDIA SERVER                                   │
│                           transcode-server service                          │
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                   │
│  │   Library    │    │    Outbox    │    │    Inbox     │                   │
│  │  /Movies     │───▶│  (1 file)    │    │  (1 file)    │───▶ Replace      │
│  │  /Shows      │    │              │    │              │     original      │
│  └──────────────┘    └──────┬───────┘    └──────▲───────┘                   │
│         │                   │                   │                           │
│         │ scan              │ SFTP download     │ SFTP upload               │
│         ▼                   ▼                   │                           │
│  ┌──────────────┐    ┌──────────────────────────┴───────┐                   │
│  │   Scanner    │    │           HTTP API               │                   │
│  │  (periodic)  │    │  POST /job/progress              │                   │
│  │              │    │  POST /job/complete              │                   │
│  └──────────────┘    │  POST /job/failed                │                   │
│                      └──────────────────────────────────┘                   │
│                                     ▲                                       │
└─────────────────────────────────────│───────────────────────────────────────┘
                                      │
                               HTTP (LAN only)
                                      │
┌─────────────────────────────────────│───────────────────────────────────────┐
│                                     ▼                                       │
│  ┌──────────────────────────────────────────────────────┐                   │
│  │           HTTP API                                   │                   │
│  │  POST /job/start   (server → client)                 │                   │
│  │  GET  /health                                        │                   │
│  └──────────────────────────────────────────────────────┘                   │
│         │                                                                   │
│         ▼                                                                   │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                   │
│  │   Download   │───▶│   Transcode  │───▶│    Upload    │                   │
│  │   (SFTP)     │    │   (ffmpeg)   │    │   (SFTP)     │                   │
│  └──────────────┘    └──────────────┘    └──────────────┘                   │
│                                                                             │
│                             ENCODER CLIENT                                  │
│                          transcode-client service                           │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Components

### transcode-client (this project)

**Responsibilities:**
1. Expose HTTP endpoint for receiving jobs
2. Download file from server's outbox via SFTP
3. Transcode using h264_nvenc (GPU)
4. Report progress periodically (configurable, default: every 10 seconds)
5. Upload transcoded file to server's inbox via SFTP
6. Notify server when upload is complete

**Video Encoding:**
- Uses NVIDIA h264_nvenc encoder for hardware acceleration
- Output format: H.264, yuv420p (8-bit), High profile
- Quality controlled via CQ value (default: 18, equivalent to CRF 18)

**Audio Handling:**
- **AAC passthrough:** If all audio streams are already AAC, they are copied without re-encoding (`-c:a copy`)
- **Non-AAC transcoding:** If any audio stream is not AAC (e.g., DTS, TrueHD, AC3, FLAC), all audio is re-encoded to AAC at 640kbps (configurable via `audio_bitrate`)
- This preserves quality while ensuring maximum compatibility with players

**State machine:**
```
IDLE ──(POST /job/start)──▶ DOWNLOADING
                                │
                         (download complete)
                                │
                                ▼
                          TRANSCODING ──(periodically)──▶ notify progress
                                │
                         (transcode complete)
                                │
                                ▼
                           UPLOADING
                                │
                         (upload complete)
                                │
                                ▼
                        NOTIFYING_COMPLETE
                                │
                                ▼
                              IDLE
```

### transcode-server (companion project)

**Responsibilities:**
1. Check if client is available before doing any work (sleep if not)
2. Scan library directories for non-H.264 files
3. Maintain a FIFO queue of files pending transcoding
4. When client is available, copy next file to outbox and notify client
5. Receive progress updates from client
6. Receive completion notification and validate transcoded file
7. Replace original with transcoded version
8. Clean up outbox/inbox

## Communication

### HTTP Endpoints

**Server (transcode-server):**
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Returns server status and current job info |
| `/scan` | POST | Trigger immediate library scan (optional path parameter) |
| `/job/progress` | POST | Client reports transcoding progress |
| `/job/complete` | POST | Client reports job completed, file uploaded |
| `/job/failed` | POST | Client reports job failure with reason |

**Client (transcode-client):**
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Returns client status (idle/busy) |
| `/job/start` | POST | Server requests client to start a job |

### File Transfer

All file transfers use SFTP over SSH:
- Client initiates connection to server (SSH keys, no password)
- Download: Client pulls from server's outbox
- Upload: Client pushes to server's inbox

### Data Flow for a Single Job

```
1. Server scans library, finds non-H.264 file
2. Server checks client /health
3. Server copies file to outbox (original remains in place)
4. Server clears inbox
5. Server POST /job/start to client with file metadata
6. Client downloads file via SFTP from outbox
7. Client starts ffmpeg transcoding
8. Client POST /job/progress periodically with % complete
9. Client completes transcoding
10. Client uploads file via SFTP to inbox
11. Client POST /job/complete to server
12. Server validates file (name, codec, size sanity) against original
13. Server deletes original, moves inbox file to original location
14. Server clears outbox and inbox
15. Repeat from step 1
```

## Error Handling

| Scenario | Behavior |
|----------|----------|
| Download fails | Client retries 3x, then notifies failure |
| Transcode fails | Client notifies server with error details |
| Upload fails | Client retries 3x, then notifies failure |
| Server notification fails | Client retries with exponential backoff |

## Security Considerations

- HTTP APIs on LAN only (no auth required, firewall restricts access)
- SSH key-based authentication for SFTP (no passwords stored)
- No sensitive data in config files
- Config stored in JSON (paths, SSH host, ports)

## Configuration

See `config.example.json` for all available options.

**Client config (key fields):**
```json
{
  "server_url": "http://server-hostname:8764",
  "ssh_host": "server-hostname",
  "ssh_port": 22,
  "ssh_user": "transcode",
  "ssh_key_path": null,
  "outbox_remote_path": "/path/to/outbox",
  "inbox_remote_path": "/path/to/inbox",
  "work_dir": "/path/to/local/workdir",
  "ffmpeg_quality": 18,
  "listen_port": 8765,
  "progress_report_interval_seconds": 10,
  "transfer_retry_count": 3,
  "ffprobe_timeout_seconds": 30,
  "audio_bitrate": "640k"
}
```

## Deployment

### Prerequisites

- Linux with Docker
- NVIDIA GPU with NVENC support
- NVIDIA Container Toolkit installed
- SSH key access to the transcode-server machine

### Install NVIDIA Container Toolkit

```bash
# Add NVIDIA package repository
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# Install
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# Configure Docker
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Verify
docker run --rm --gpus all nvidia/cuda:12.2.0-runtime-ubuntu22.04 nvidia-smi
```

### Set Up SSH Keys

```bash
# Generate an SSH key pair (if you don't have one)
ssh-keygen -t ed25519 -f ~/.ssh/transcode_key -N ""

# Copy the public key to the server
ssh-copy-id -i ~/.ssh/transcode_key.pub transcode@server-hostname

# Test the connection (should not prompt for password)
ssh -i ~/.ssh/transcode_key transcode@server-hostname "echo 'SSH OK'"
```

### Configure and Start

**Create directory structure:**

```bash
mkdir -p /opt/transcode-client/{workdir,logs}
```

**Create `/opt/transcode-client/config.json`:**

```json
{
  "server_url": "http://SERVER_IP:8764",
  "ssh_host": "SERVER_IP",
  "ssh_port": 22,
  "ssh_user": "transcode",
  "ssh_key_path": "/home/appuser/.ssh/transcode_key",
  "outbox_remote_path": "/srv/transcode/outbox",
  "inbox_remote_path": "/srv/transcode/inbox",
  "work_dir": "/data/workdir",
  "ffmpeg_quality": 18,
  "listen_host": "0.0.0.0",
  "listen_port": 8765,
  "progress_report_interval_seconds": 10,
  "log_level": "INFO",
  "log_dir": "/app/logs",
  "log_retention_days": 3
}
```

**Start with Docker Compose:**

```bash
cd /opt/transcode-client
docker compose up -d

# Check logs
docker compose logs -f
```

### Verify

```bash
curl http://localhost:8765/health
```

Expected response:
```json
{
  "status": "ok",
  "state": "idle",
  "current_job_id": null
}
```

### Network Requirements

| From | To | Port | Protocol | Purpose |
|------|-----|------|----------|---------|
| Client | Server | 8764 | HTTP | Status updates, job notifications |
| Server | Client | 8765 | HTTP | Job dispatch, health checks |
| Client | Server | 22 | SSH/SFTP | File transfers |

**Firewall configuration:**

```bash
# Allow transcode-server to connect
sudo ufw allow from SERVER_IP to any port 8765
```

### Troubleshooting

**GPU not detected:**
- Verify NVIDIA Container Toolkit is installed
- Check GPU is visible: `docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi`
- Ensure docker-compose.yml has the GPU reservation configured

**SFTP connection failures:**
- Verify SSH keys are properly mounted (`~/.ssh:/home/appuser/.ssh:ro`)
- Test SSH connection manually: `ssh -i /path/to/key transcode@server`
- Check `ssh_host`, `ssh_port`, and `ssh_user` in config.json

**Transcoding failures:**
- Check ffmpeg has NVENC support: `docker exec transcode-client ffmpeg -encoders | grep nvenc`
- Verify GPU memory is sufficient for the video being transcoded
- Review logs for ffmpeg error messages

**Large file size after transcoding:**
- This is expected. H.264 is less efficient than HEVC. Files may be 2-4x larger.
- Adjust `ffmpeg_quality` (lower = better quality but larger files, range 0-51, default 18)
