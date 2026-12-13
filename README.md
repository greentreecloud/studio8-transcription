# Studio 8, Washington — Transcription System

Self-hosted audio/video transcription with speaker diarization and SMPTE timecodes.
Built on WhisperX and pyannote, running on a local GPU server.

---

## What it does

- Transcribes audio and video files (MXF, MP4, MOV, MP3, WAV, and more)
- Outputs plain-text transcripts with SMPTE timecodes and speaker labels
- Two workflows: manual upload via web GUI, and automated ingest from a NAS via watchfolder
- Batch mode: all clips from a camera card ingested into one combined transcript
- Supports 99 languages with per-file auto-detection (first 30 s, then explicit transcription to prevent silent translation)
- Priority queue — manual uploads always jump ahead of automated jobs
- Service watchdog — monitors all services, restarts on failure, detects stuck jobs via worker heartbeat (with attempt limit)
- Optional login for the web GUI (HTTP Basic Auth)
- Correct SMPTE timecodes for all frame rates, including 29.97 / 59.94 drop-frame
- Config file monitoring — automatically restarts affected services when config changes, waits for any running job to finish first
- Large-file handling — files over a configurable size are referenced directly from source instead of copied, preventing the watchfolder from stalling on multi-GB media
- Orphaned staging file cleanup — periodic removal of leftover files from interrupted jobs
- Retry mechanism — failed jobs can be requeued manually from the Queue page, with a configurable retry limit
- Persistent download links — completed transcripts remain downloadable from the Queue page after a reload
- Self-update script with dry-run mode, automatic backup, and rollback
- Configurable compute type (`float16` / `int8` / `float32`) for compatibility with older GPUs

---

## Stack

- **Transcription:** WhisperX large-v3
- **Diarization:** pyannote/speaker-diarization-3.1
- **Web GUI:** FastAPI + nginx (HTTPS)
- **Queue:** SQLite (WAL mode, multi-process safe)
- **Platform:** Ubuntu Server 24.04 · NVIDIA GPU (tested on Quadro RTX 4000)

---

## Getting started

See [SETUP.md](SETUP.md) for the full installation guide. In short:

```bash
git clone https://github.com/greentreecloud/studio8-transcription.git /opt/transcription
cd /opt/transcription
cp config.yaml.example config.yaml
cp watchfolders.yaml.example watchfolders.yaml
cp .env.example .env
# Edit config.yaml and .env with your values, then follow SETUP.md
# (virtualenv, dependencies, systemd services, nginx)
```

---

## Repository structure

| File | Purpose |
|---|---|
| `app.py` | Web GUI (FastAPI) — Upload, Queue, Status pages |
| `worker.py` | GPU transcription worker |
| `watchfolder.py` | Watchfolder daemon — single and batch mode |
| `transcribe.py` | Core transcription pipeline |
| `service_watchdog.py` | Service monitor and config file watcher |
| `jobstore.py` | SQLite job queue interface |
| `settings.py` | Config loader — typed access to config.yaml |
| `update.sh` | Self-update script with dry-run, backup and rollback |
| `requirements.txt` | Python dependencies |
| `config.yaml.example` | Configuration template |
| `watchfolders.yaml.example` | Watchfolder template |
| `.env.example` | Secrets template |
| `SETUP.md` | Full setup guide |
| `CHANGELOG.md` | Release notes |
| `tests/smoke_test.py` | Smoke tests (no GPU required) |

---

## Configuration files

| File | Purpose |
|---|---|
| `config.yaml` | Branding, colors, model, priorities, runtime settings |
| `watchfolders.yaml` | Watchfolder sources, modes, output paths |
| `.env` | Secrets only — `HF_TOKEN`, `WEBHOOK_SECRET`, `WEB_USER`, `WEB_PASSWORD` |

---

## Web interface

| URL | Purpose |
|---|---|
| `https://server/` | Upload GUI — manual transcription |
| `https://server/queue` | Queue monitor — all jobs |
| `https://server/system` | System status — GPU, services, disk |

---

## Updating

```bash
./update.sh --dryrun        # preview what would change (no root needed)
sudo ./update.sh             # back up, pull latest release, restart services
sudo ./update.sh --rollback  # restore the previous backup
```

The Git branch used for updates is set via `runtime.update_branch` in `config.yaml` (defaults to `main`).
The repository is taken from `runtime.update_repo`, or from the git remote `origin` if empty.
If the repository has no published releases, `update.sh` updates to the newest commit of that branch.

See [CHANGELOG.md](CHANGELOG.md) for the list of changes.

---

## Version

1.0.1
