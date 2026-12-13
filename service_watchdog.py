"""
service_watchdog.py
───────────────────
Monitors all three transcription services and restarts them if they fail.
Also detects stuck worker jobs (no worker heartbeat for stuck_job_timeout s).
Also watches config files for changes — waits for any running job to finish
before restarting affected services.

Runs as a fourth systemd service: transcription-watchdog

Log file: /var/log/transcription_watchdog.log
"""

import logging
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

from jobstore import get_jobs, requeue_or_fail
from settings import cfg

# ── Configuration ─────────────────────────────────────────────────────────────
POLL_INTERVAL     = cfg.watchdog.poll_interval
STUCK_JOB_TIMEOUT = cfg.watchdog.stuck_job_timeout
MAX_ATTEMPTS      = cfg.watchdog.max_attempts
LOG_FILE          = "/var/log/transcription_watchdog.log"
INSTALL_DIR       = Path(__file__).parent

SERVICES = [
    "transcription-worker",
    "transcription-watchfolder",
    "transcription-webgui",
]

# Config files to monitor — any change triggers a full service restart
# (after waiting for any running job to complete)
CONFIG_FILES = [
    INSTALL_DIR / "config.yaml",
    INSTALL_DIR / "watchfolders.yaml",
]

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [WATCHDOG] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE),
    ]
)
log = logging.getLogger(__name__)


# ── Service checks ────────────────────────────────────────────────────────────

def is_active(service: str) -> bool:
    """Return True if the service is active according to systemctl."""
    try:
        r = subprocess.run(
            ["systemctl", "is-active", service],
            capture_output=True, text=True, timeout=5
        )
        return r.stdout.strip() == "active"
    except Exception:
        return False


def restart_service(service: str, reason: str = ""):
    """Restart a systemd service and log the event."""
    msg = f"Restarting '{service}'"
    if reason:
        msg += f" — {reason}"
    log.warning(msg)
    try:
        subprocess.run(
            ["systemctl", "restart", service],
            timeout=30, check=True
        )
        time.sleep(3)
        if is_active(service):
            log.info(f"Service '{service}' restarted successfully")
        else:
            log.error(f"Service '{service}' failed to restart — manual intervention required")
    except subprocess.CalledProcessError as e:
        log.error(f"Failed to restart '{service}': {e}")
    except Exception as e:
        log.error(f"Unexpected error restarting '{service}': {e}")


def check_services():
    """Check all services and restart any that are not active."""
    for service in SERVICES:
        if not is_active(service):
            restart_service(service, reason="service not active")


# ── Job state ─────────────────────────────────────────────────────────────────

def is_job_running() -> bool:
    """Return True if any job is currently in 'running' state."""
    try:
        jobs = get_jobs(100)
        return any(j.get("status") == "running" for j in jobs)
    except Exception:
        return False


def wait_for_idle(timeout: int = 7200, check_interval: int = 10) -> bool:
    """
    Wait until no job is running, up to timeout seconds.
    Returns True if idle, False if timed out.
    """
    waited = 0
    while is_job_running():
        if waited == 0:
            log.info("Config change detected — waiting for running job to finish before restart…")
        time.sleep(check_interval)
        waited += check_interval
        if waited % 60 == 0:
            log.info(f"Still waiting for job to finish… ({waited}s elapsed)")
        if waited >= timeout:
            log.warning(f"Timed out after {timeout}s waiting for job — restarting anyway")
            return False
    return True


# ── Config file monitoring ────────────────────────────────────────────────────

def get_mtimes() -> dict:
    """Return a dict of {Path: mtime} for all monitored config files."""
    mtimes = {}
    for path in CONFIG_FILES:
        try:
            mtimes[path] = path.stat().st_mtime
        except FileNotFoundError:
            mtimes[path] = 0
    return mtimes


def check_config_changes(last_mtimes: dict) -> dict:
    """
    Compare current mtimes to last known mtimes.
    If any file changed, wait for idle, restart all services.
    Returns updated mtimes dict.
    """
    current_mtimes = get_mtimes()

    changed = [
        p for p in CONFIG_FILES
        if current_mtimes.get(p, 0) != last_mtimes.get(p, 0)
        and last_mtimes.get(p, 0) != 0   # ignore first run
    ]

    if changed:
        for path in changed:
            log.info(f"Config file changed: {path.name}")

        wait_for_idle()

        log.info("Restarting all services after config change…")
        for service in SERVICES:
            restart_service(service, reason=f"config changed: {', '.join(p.name for p in changed)}")

    return current_mtimes


# ── Stuck job detection ───────────────────────────────────────────────────────

def check_stuck_jobs():
    """
    Detect jobs in 'running' state whose worker heartbeat has stopped.
    Requeues them (or marks them as error after watchdog.max_attempts
    attempts) and restarts the worker.

    The worker refreshes heartbeat_at every 30 s while a job runs, so long
    files are no longer mistaken for stuck jobs.
    """
    try:
        jobs = get_jobs(100)
    except Exception as e:
        log.error(f"Could not read job queue: {e}")
        return

    now = datetime.now()
    for job in jobs:
        if job.get("status") != "running":
            continue

        # Newest sign of life: heartbeat or last progress update
        stamps = [job.get("heartbeat_at") or "", job.get("updated_at") or ""]
        try:
            last_seen = max(datetime.fromisoformat(s) for s in stamps if s)
        except ValueError:
            continue

        age = (now - last_seen).total_seconds()
        if age > STUCK_JOB_TIMEOUT:
            log.warning(
                f"Job '{job['filename']}' [{job['id']}] has had no worker heartbeat "
                f"for {int(age/60)} minutes — restarting worker"
            )
            try:
                new_status = requeue_or_fail(
                    job["id"], "Stuck (no worker heartbeat)", MAX_ATTEMPTS)
                if new_status == "error":
                    log.error(f"Job [{job['id']}] reached {MAX_ATTEMPTS} attempts — marked as error")
                restart_service("transcription-worker", reason="stuck job detected")
            except Exception as e:
                log.error(f"Could not requeue stuck job [{job['id']}]: {e}")


# ── Database check ────────────────────────────────────────────────────────────

def check_database():
    """Verify the job database is reachable (read-only check)."""
    try:
        get_jobs(1)
    except Exception as e:
        log.error(f"Database check failed: {e}")


# ── Orphaned staging files ────────────────────────────────────────────────────

STAGING_DIR = Path(cfg.runtime.output_dir) / "staging"
STAGING_MAX_AGE = cfg.watchdog.staging_max_age_hours * 3600

def check_staging_dir():
    """
    Remove orphaned staging files older than STAGING_MAX_AGE seconds.
    These can accumulate if a job fails before its normal cleanup runs
    (e.g. crash, forced restart) and silently fill the disk over time.
    """
    if not STAGING_DIR.exists():
        return

    now = time.time()
    removed = 0
    freed_bytes = 0

    try:
        for f in STAGING_DIR.iterdir():
            if not f.is_file():
                continue
            age = now - f.stat().st_mtime
            if age > STAGING_MAX_AGE:
                try:
                    size = f.stat().st_size
                    f.unlink()
                    removed += 1
                    freed_bytes += size
                except Exception as e:
                    log.warning(f"Could not remove orphaned staging file {f.name}: {e}")
    except Exception as e:
        log.error(f"Could not scan staging directory: {e}")
        return

    if removed:
        freed_mb = freed_bytes / (1024 * 1024)
        log.warning(
            f"Removed {removed} orphaned staging file(s) older than "
            f"{STAGING_MAX_AGE//3600}h — freed {freed_mb:.1f} MB"
        )


# ── Main loop ─────────────────────────────────────────────────────────────────

def run():
    Path(LOG_FILE).touch(exist_ok=True)

    log.info(f"Watchdog started — checking every {POLL_INTERVAL}s")
    log.info(f"Monitoring services: {', '.join(SERVICES)}")
    log.info(f"Monitoring config files: {', '.join(p.name for p in CONFIG_FILES)}")
    log.info(f"Stuck job timeout: {STUCK_JOB_TIMEOUT}s without heartbeat, max {MAX_ATTEMPTS} attempts")
    log.info(f"Staging cleanup: files older than {STAGING_MAX_AGE//3600}h in {STAGING_DIR}")

    # Record initial mtimes — changes are only detected after first poll
    last_mtimes = get_mtimes()
    last_staging_check = 0

    while True:
        try:
            check_services()
            check_database()
            check_stuck_jobs()
            last_mtimes = check_config_changes(last_mtimes)

            # Staging cleanup runs every 10 minutes, not every poll cycle
            if time.time() - last_staging_check > 600:
                check_staging_dir()
                last_staging_check = time.time()
        except Exception as e:
            log.error(f"Unexpected error in watchdog loop: {e}")

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    run()