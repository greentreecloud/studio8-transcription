# Changelog

All notable changes to this project are documented here.

## [1.0.1] — 2026-12-13

Bug-fix and hardening release. Read **Upgrade notes** before updating.

### Fixed — critical
- **Worker crashed after every job.** The `def cleanup_gpu():` line was missing
  in `worker.py`; its body had been merged into `deliver()`. The `finally` block
  therefore raised `NameError` after every job, success or failure, and the
  worker process exited and was restarted by systemd/the watchdog.
- **Wrong frame rate in timecodes.** ffprobe was not asked for `r_frame_rate`,
  so every file was treated as 25 fps. The frame rate is now read from the
  video stream. Timecodes for 23.976 / 29.97 / 50 / 59.94 fps material are
  correct now.
- **Drop-frame timecode.** 29.97 / 59.94 fps drop-frame timecodes (`HH:MM:SS;FF`)
  are now parsed and generated with proper drop-frame arithmetic, so
  timestamps no longer drift by about 3.6 s per hour. Fractional rates are
  converted frame-accurately.
- **Batch jobs ignored the language setting.** `batch_transcribe()` only used
  the global default; the per-watchfolder `language:` value (and the job's
  language) is now passed through.
- **Endless requeue loop for long files.** The watchdog treated any job without
  a progress update for `stuck_job_timeout` (1 h) as stuck, which includes
  the transcription step of long files. That job was requeued and restarted
  forever. The worker now sends a heartbeat every 30 s while a job runs, and
  only a stopped heartbeat counts as stuck.
- **Crash loops on poison files.** Jobs now count their automatic start attempts.
  After `watchdog.max_attempts` (default 3) interrupted runs (worker crash,
  stuck detection, restart), a job is marked as error instead of being
  requeued again. A manual retry from the GUI resets the counter.

### Security
- **Optional login for the web GUI** (HTTP Basic Auth) via `WEB_USER` /
  `WEB_PASSWORD` in `.env`. While these are unset, a warning is logged on startup.
- **Removed `/webhook/debug`.** It was unauthenticated and echoed and logged all
  request headers, including `X-Webhook-Secret`.
- **The ingest webhook needs a secret.** With an empty `WEBHOOK_SECRET`,
  `/webhook/ingest-complete` was open to anyone. It now answers 503 in that case.
- **Upload hardening:** uploaded filenames are sanitized (no path parts or
  special characters), uploads are size-limited (`runtime.max_upload_gb`,
  default 20 GB, HTTP 413), and the language parameter is validated.

### Fixed — other
- **Faster language detection.** Auto-detection used to transcribe the
  *entire* file once only to detect its language, which roughly doubled the
  GPU time. It now uses WhisperX `detect_language()` on the first 30 s, with a
  30-second transcription as fallback.
- **Webhook output targets and language.** The ingest webhook now honours
  `outputs:` lists (e.g. `same_as_source` plus an archive) and the
  watchfolder's `language:`, like the batch poller. Before, it only read
  `output:`, so the example config sent transcripts to the default folder.
- **Database location.** `jobstore.db` now follows `runtime.output_dir` from
  `config.yaml`, like every other module. Before, it only used the `OUTPUT_DIR`
  env var and otherwise `./output`. `OUTPUT_DIR` still overrides it.
- **No duplicate batch transcripts after restart.** A card folder whose
  combined transcript already exists is skipped. This matters with
  `delete_done_file: false`, where every card used to be transcribed again
  after each watchfolder restart.
- **Atomic job claiming.** `claim_next_job()` now runs in a single
  `BEGIN IMMEDIATE` transaction.
- **A batch where every clip fails** is now reported as an error instead of
  "done" with an empty transcript.
- **`update.sh --dryrun` works without root.** Before, `tee` failed on
  `/var/log/...` and `set -o pipefail` aborted the script at its first output line.
- **Update source.** `update.sh` and the update banner on `/system` used a
  hard-coded upstream repository. The repository now comes from
  `runtime.update_repo` or, if that is empty, from the git remote `origin`.
  If the repository has no releases, `update.sh` updates to the newest
  commit of `runtime.update_branch` (fast-forward only).
- **Per-entry `poll_interval`** for single-mode polling watchfolders is now
  honoured. Before, every poller used the global interval.
- **Status page** (`/system`) also shows the watchdog service.
- **Version comparison.** `VERSION`, `config.yaml` and release tags are compared
  without a leading `v`, so `v1.0.1` and `1.0.1` count as the same version.

### Changed
- `transcribe.py`: the single-file and batch pipelines share one implementation
  (`_run_pipeline`, `_append_segments`). The unused `_transcribe_single_for_batch()`
  was removed. Transcript output format is unchanged, except that drop-frame
  timecodes use `;` before the frame field.
- `requirements.txt`: pinned `whisperx>=3.8,<4` and `pyannote.audio>=4,<5`. The
  code uses the pyannote 4 API, which whisperx 3.5–3.7 does not install.
  SETUP.md pins the matching PyTorch 2.8.
- Docs: removed references to the deleted `install.sh`, updated clone URLs,
  documented the new settings, replaced the outdated `BATCH_POLL_INTERVAL`
  env var with `runtime.batch_poll_interval`, and documented `poll`,
  `poll_interval` and `subfolder_glob` in `watchfolders.yaml.example`.
- Added `tests/smoke_test.py`, which runs without a GPU.

### New settings
| File | Key | Default | Purpose |
|---|---|---|---|
| `config.yaml` | `runtime.update_repo` | `""` | GitHub repo for updates (empty = git remote `origin`) |
| `config.yaml` | `runtime.max_upload_gb` | `20.0` | Upload size limit |
| `config.yaml` | `watchdog.max_attempts` | `3` | Automatic attempts per job |
| `config.yaml` | `watchdog.stuck_job_timeout` | `600` (was `3600`) | Now: seconds **without worker heartbeat** |
| `.env` | `WEB_USER`, `WEB_PASSWORD` | — | GUI login |

### Upgrade notes
1. Add `WEB_USER` and `WEB_PASSWORD` to `.env` to enable the GUI login.
   Browsers ask for the credentials once per session.
2. Make sure `WEBHOOK_SECRET` is set if your ingest system uses the webhook.
3. Optionally set `watchdog.stuck_job_timeout: 600` and `watchdog.max_attempts: 3`
   in `config.yaml`. An existing value of `3600` still works but now means one
   hour **without heartbeat**.
4. If you changed `runtime.output_dir` but not `OUTPUT_DIR`, the job database
   moves to the configured directory. Move the old `jobstore.db` if you want
   to keep the job history.
5. Update the Python dependencies (`pip install -r requirements.txt`). Use
   PyTorch 2.8 as described in SETUP.md.
6. Anything that used `/webhook/debug` must be switched to the regular webhook.

## [1.0.0]
- Initial release: WhisperX + pyannote transcription, web GUI, watchfolder
  (single and batch mode), priority queue, service watchdog, update script.
