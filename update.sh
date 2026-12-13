#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# update.sh — Studio 8 Transcription System
# Updates the system to the latest GitHub release with automatic backup.
#
# Usage:
#   ./update.sh --dryrun          # Preview (no root required)
#   sudo ./update.sh              # Update to latest release (or branch head)
#   sudo ./update.sh --rollback   # Restore previous backup
#
# The GitHub repository is taken from runtime.update_repo in config.yaml,
# or — if empty — from the git remote "origin" of $INSTALL_DIR.
# If the repository has no releases, the script updates to the newest
# commit of runtime.update_branch instead.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

INSTALL_DIR="/opt/transcription"
BACKUP_DIR="/opt/transcription_backup"
LOG_FILE="/var/log/transcription_update.log"

RED='\033[0;31m'; GREEN='\033[0;32m'; AMBER='\033[0;33m'
BLUE='\033[0;34m'; BOLD='\033[1m'; RESET='\033[0m'
CYAN='\033[0;36m'

# Write to the log file only when it is writable (dry-run works without root;
# previously tee failed there and set -o pipefail aborted the script)
_out()    { if [[ -w "$LOG_FILE" ]]; then echo -e "$*" | tee -a "$LOG_FILE"; else echo -e "$*"; fi; }
log()     { _out "${BLUE}▶${RESET} $*"; }
ok()      { _out "${GREEN}✓${RESET} $*"; }
warn()    { _out "${AMBER}⚠${RESET} $*"; }
fail()    { _out "${RED}✗ ERROR:${RESET} $*"; exit 1; }
norm()    { local v="${1//[[:space:]]/}"; echo "${v#[vV]}"; }
drylog()  { echo -e "${CYAN}  [dry-run]${RESET} $*"; }

# Parse arguments
DRYRUN=false
ROLLBACK=false
for arg in "$@"; do
    case "$arg" in
        --dryrun)   DRYRUN=true ;;
        --rollback) ROLLBACK=true ;;
    esac
done

# Read update_branch / update_repo from config.yaml
read_cfg() {  # $1 = key under runtime, $2 = default
    local value=""
    if command -v python3 &>/dev/null && [[ -f "$INSTALL_DIR/config.yaml" ]]; then
        value=$(python3 - "$INSTALL_DIR/config.yaml" "$1" <<'PY' 2>/dev/null || true
import sys, yaml
try:
    cfg = yaml.safe_load(open(sys.argv[1])) or {}
    print((cfg.get("runtime") or {}).get(sys.argv[2]) or "")
except Exception:
    print("")
PY
)
    fi
    echo "${value:-$2}"
}
UPDATE_BRANCH=$(read_cfg update_branch main)
REPO=$(read_cfg update_repo "")
if [[ -z "$REPO" ]]; then
    ORIGIN_URL=$(git -C "$INSTALL_DIR" remote get-url origin 2>/dev/null || true)
    REPO=$(echo "$ORIGIN_URL" | sed -nE 's#.*github\.com[:/]([^/]+/[^/]+)$#\1#p' | sed -E 's#\.git/?$##; s#/$##')
fi

# ── Preflight ─────────────────────────────────────────────────────────────────
[[ -d "$INSTALL_DIR" ]] || fail "Install directory not found: $INSTALL_DIR"

if ! $DRYRUN; then
    [[ $EUID -eq 0 ]] || fail "This script must be run as root (use sudo) unless using --dryrun"
    touch "$LOG_FILE"
    echo "" >> "$LOG_FILE"
    echo "════════════════════════════════════════" >> "$LOG_FILE"
    echo "$(date '+%Y-%m-%d %H:%M:%S') — Update started" >> "$LOG_FILE"
fi

# ── Rollback ──────────────────────────────────────────────────────────────────
if $ROLLBACK; then
    echo ""
    echo -e "${BOLD}╔══════════════════════════════════════════╗${RESET}"
    echo -e "${BOLD}║   Transcription System — Rollback        ║${RESET}"
    echo -e "${BOLD}╚══════════════════════════════════════════╝${RESET}"
    echo ""

    [[ -d "$BACKUP_DIR" ]] || fail "No backup found at $BACKUP_DIR"

    # Show backup info
    if [[ -f "$BACKUP_DIR/VERSION" ]]; then
        BACKUP_VERSION=$(cat "$BACKUP_DIR/VERSION")
        log "Backup version: $BACKUP_VERSION"
    fi
    if [[ -f "$BACKUP_DIR/.backup_timestamp" ]]; then
        log "Backup created: $(cat "$BACKUP_DIR/.backup_timestamp")"
    fi

    echo ""
    read -rp "$(echo -e "${BOLD}Restore this backup? All current changes will be lost. [y/N]: ${RESET}")" CONFIRM
    [[ "${CONFIRM,,}" == "y" ]] || { echo "Aborted."; exit 0; }

    log "Stopping services…"
    systemctl stop transcription-worker transcription-watchfolder \
        transcription-webgui transcription-watchdog 2>/dev/null || true

    log "Restoring backup…"
    # Restore Python files and config (not venv, not .env, not output/)
    rsync -a --exclude='.env' --exclude='output/' --exclude='venv/' \
        "$BACKUP_DIR/" "$INSTALL_DIR/"

    log "Restarting services…"
    systemctl start transcription-worker transcription-watchfolder \
        transcription-webgui transcription-watchdog

    RESTORED_VERSION=$(cat "$INSTALL_DIR/VERSION" 2>/dev/null || echo "unknown")
    ok "Rollback complete — restored to $RESTORED_VERSION"
    exit 0
fi

# ── Check for update ──────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}╔══════════════════════════════════════════╗${RESET}"
if $DRYRUN; then
echo -e "${BOLD}║   Transcription System — Dry Run         ║${RESET}"
else
echo -e "${BOLD}║   Transcription System — Update          ║${RESET}"
fi
echo -e "${BOLD}╚══════════════════════════════════════════╝${RESET}"
echo ""

if $DRYRUN; then
    echo -e "${CYAN}  Dry-run mode — no changes will be made${RESET}"
    echo ""
fi

[[ -n "$REPO" ]] || fail "Could not determine GitHub repository — set runtime.update_repo in config.yaml"

CURRENT_VERSION=$(cat "$INSTALL_DIR/VERSION" 2>/dev/null || echo "unknown")
log "Repository:      $REPO"
log "Current version: $CURRENT_VERSION"
log "Update branch:   $UPDATE_BRANCH"

# Fetch latest release from GitHub API
log "Checking GitHub for latest release…"
HTTP_CODE=$(curl -s -o /tmp/transcription_release.json -w '%{http_code}' \
    "https://api.github.com/repos/$REPO/releases/latest" || echo "000")
RELEASE_JSON=$(cat /tmp/transcription_release.json 2>/dev/null || true)
rm -f /tmp/transcription_release.json

UPDATE_MODE="release"
if [[ "$HTTP_CODE" == "404" ]]; then
    # Repository has no releases — follow the configured branch instead
    UPDATE_MODE="branch"
elif [[ "$HTTP_CODE" != "200" || -z "$RELEASE_JSON" ]]; then
    fail "Could not reach GitHub API (HTTP $HTTP_CODE) — check internet connection"
fi

if [[ "$UPDATE_MODE" == "release" ]]; then
    LATEST_VERSION=$(echo "$RELEASE_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin)['tag_name'])" 2>/dev/null || echo "")
    RELEASE_NOTES=$(echo "$RELEASE_JSON" | python3 -c "import sys,json; print((json.load(sys.stdin).get('body') or '')[:500])" 2>/dev/null || echo "")
    RELEASE_DATE=$(echo "$RELEASE_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin)['published_at'][:10])" 2>/dev/null || echo "")

    [[ -n "$LATEST_VERSION" ]] || fail "Could not parse latest release from GitHub"
    log "Latest release:  $LATEST_VERSION ($RELEASE_DATE)"

    # Compare without a leading "v" — VERSION may say v1.0.1, the tag 1.0.1
    if [[ "$(norm "$CURRENT_VERSION")" == "$(norm "$LATEST_VERSION")" ]]; then
        ok "Already on the latest version ($CURRENT_VERSION) — nothing to do."
        exit 0
    fi
else
    warn "No releases published for $REPO — updating to the head of branch '$UPDATE_BRANCH'"
    LOCAL_SHA=$(git -C "$INSTALL_DIR" rev-parse HEAD 2>/dev/null || echo "")
    REMOTE_SHA=$(git -C "$INSTALL_DIR" ls-remote origin "refs/heads/$UPDATE_BRANCH" 2>/dev/null | cut -f1)
    [[ -n "$REMOTE_SHA" ]] || fail "Branch '$UPDATE_BRANCH' not found on origin"
    if [[ "$LOCAL_SHA" == "$REMOTE_SHA" ]]; then
        ok "Already on the newest commit of '$UPDATE_BRANCH' (${LOCAL_SHA:0:7}) — nothing to do."
        exit 0
    fi
    LATEST_VERSION="$UPDATE_BRANCH@${REMOTE_SHA:0:7}"
    RELEASE_NOTES=""
    log "Branch head:     ${REMOTE_SHA:0:7} (local: ${LOCAL_SHA:0:7})"
fi

echo ""
echo -e "${BOLD}Update available:${RESET} $CURRENT_VERSION → $LATEST_VERSION"
if [[ -n "$RELEASE_NOTES" ]]; then
    echo ""
    echo -e "${BOLD}Release notes:${RESET}"
    echo "$RELEASE_NOTES" | head -20
fi
echo ""

if $DRYRUN; then
    echo -e "${CYAN}${BOLD}Dry-run summary — what would happen:${RESET}"
    drylog "Create backup: $INSTALL_DIR → $BACKUP_DIR"
    drylog "Stop services: transcription-worker, transcription-watchfolder, transcription-webgui, transcription-watchdog"
    if [[ "$UPDATE_MODE" == "release" ]]; then
        drylog "Run: git fetch --tags && git checkout $LATEST_VERSION"
    else
        drylog "Run: git checkout $UPDATE_BRANCH && git pull --ff-only origin $UPDATE_BRANCH"
    fi
    drylog "Run: pip install -r requirements.txt"
    drylog "Start services"
    echo ""
    echo -e "${CYAN}  No changes made. Run without --dryrun to apply the update.${RESET}"
    echo ""
    exit 0
fi

read -rp "$(echo -e "${BOLD}Proceed with update? [y/N]: ${RESET}")" CONFIRM
[[ "${CONFIRM,,}" == "y" ]] || { echo "Aborted."; exit 0; }

# ── Backup ────────────────────────────────────────────────────────────────────
log "Creating backup at $BACKUP_DIR…"
rm -rf "$BACKUP_DIR"
rsync -a --exclude='.env' --exclude='output/' --exclude='venv/' \
    "$INSTALL_DIR/" "$BACKUP_DIR/"
echo "$(date '+%Y-%m-%d %H:%M:%S')" > "$BACKUP_DIR/.backup_timestamp"
ok "Backup created (version $CURRENT_VERSION)"

# ── Stop services ─────────────────────────────────────────────────────────────
log "Stopping services…"
systemctl stop transcription-worker transcription-watchfolder \
    transcription-webgui transcription-watchdog 2>/dev/null || true
ok "Services stopped"

# ── Pull update ───────────────────────────────────────────────────────────────
log "Pulling $LATEST_VERSION from GitHub (branch: $UPDATE_BRANCH)…"
cd "$INSTALL_DIR"
if [[ "$UPDATE_MODE" == "release" ]]; then
    git fetch --tags origin
    git checkout "$LATEST_VERSION" 2>/dev/null || fail "Could not check out $LATEST_VERSION"
else
    git fetch origin "$UPDATE_BRANCH"
    git checkout "$UPDATE_BRANCH"
    git pull --ff-only origin "$UPDATE_BRANCH" || fail "Fast-forward pull failed — local changes in $INSTALL_DIR?"
fi

ok "Code updated to $LATEST_VERSION"

# ── Update dependencies ───────────────────────────────────────────────────────
log "Updating Python dependencies…"
"$INSTALL_DIR/venv/bin/pip" install -q -r "$INSTALL_DIR/requirements.txt"
ok "Dependencies updated"

# ── Restart services ──────────────────────────────────────────────────────────
log "Starting services…"
systemctl start transcription-worker transcription-watchfolder \
    transcription-webgui transcription-watchdog
sleep 3

FAILED=()
for svc in transcription-worker transcription-watchfolder transcription-webgui transcription-watchdog; do
    systemctl is-active --quiet "$svc" || FAILED+=("$svc")
done

if [[ ${#FAILED[@]} -gt 0 ]]; then
    warn "These services failed to start: ${FAILED[*]}"
    warn "Run 'sudo ./update.sh --rollback' to restore the previous version"
else
    ok "All services running"
fi

# ── Summary ───────────────────────────────────────────────────────────────────
NEW_VERSION=$(cat "$INSTALL_DIR/VERSION" 2>/dev/null || echo "$LATEST_VERSION")
echo ""
echo -e "${GREEN}${BOLD}✓ Update complete: $CURRENT_VERSION → $NEW_VERSION${RESET}"
echo ""
echo -e "  Rollback available: ${BOLD}sudo ./update.sh --rollback${RESET}"
echo -e "  Update log:         ${BOLD}$LOG_FILE${RESET}"
echo ""