#!/usr/bin/env bash
# Pulls dmlbeast's nightly RUCAI backups to this Mac, so a copy lives off the
# server. A mirror: what the server has dropped after 14 days goes here too.
#
# Run daily by launchd (deploy/launchd/dk.rucai.backup-pull.plist), which also
# runs a missed run when the Mac wakes. Says so in a notification when the
# newest backup is more than two days old -- a backup that silently stopped is
# the one that is missing on the day it is needed.
#
# The backups hold student conversations, interview audio and the server's
# .env with its secrets: keep DEST off iCloud and on an encrypted disk.
set -euo pipefail

SERVER="${RUCAI_SERVER:-frede@212.27.13.34}"
PORT="${RUCAI_SERVER_PORT:-2111}"
DEST="${RUCAI_MAC_BACKUP_DIR:-$HOME/RUCAI-backups}"
MAX_AGE_HOURS="${RUCAI_BACKUP_MAX_AGE_HOURS:-48}"

notify() {
  osascript -e "display notification \"$1\" with title \"RUCAI-backup\"" >/dev/null 2>&1 || true
}

mkdir -p "$DEST"
chmod 700 "$DEST"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] pulling from $SERVER"

# -H keeps the server's hard-linked data snapshots as hard links here as well.
if ! rsync -aH --delete -e "ssh -p $PORT -o BatchMode=yes -o ConnectTimeout=20 -o ControlMaster=no -o ControlPath=none" \
    "$SERVER:rucai-backups/nightly/" "$DEST/nightly/"; then
  notify "Kunne ikke hente backup fra dmlbeast. Se $DEST/pull.log"
  exit 1
fi

newest="$(ls -1 "$DEST/nightly"/db-*.dump 2>/dev/null | tail -1 || true)"
if [ -z "$newest" ]; then
  notify "Der er ingen database-backup på dmlbeast."
  exit 1
fi
age_hours=$(( ( $(date +%s) - $(stat -f %m "$newest") ) / 3600 ))
if [ "$age_hours" -gt "$MAX_AGE_HOURS" ]; then
  notify "Nyeste backup er ${age_hours} timer gammel – den natlige backup på dmlbeast kører måske ikke."
fi
echo "[$(date '+%Y-%m-%d %H:%M:%S')] ok: newest $(basename "$newest"), ${age_hours} h old, $(du -sh "$DEST/nightly" | cut -f1) in all"

# The disk RUCAI's database and files live on is shared with other people's
# models and experiments. Full, the database stops writing and rucai.dk goes
# down with it -- so say so well before.
MIN_FREE_GB="${RUCAI_MIN_FREE_GB:-100}"
free_gb="$(ssh -p "$PORT" -o BatchMode=yes -o ConnectTimeout=20 -o ControlMaster=no -o ControlPath=none "$SERVER" \
  'df -BG --output=avail / | tail -1' 2>/dev/null | tr -dc 0-9 || true)"
if [ -n "$free_gb" ]; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] dmlbeast: ${free_gb} GB free"
  if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
    notify "Kun ${free_gb} GB fri på dmlbeast. Under ${MIN_FREE_GB} GB – ryd op, før databasen løber tør for plads."
  fi
fi

# And the other way: the git history, every branch, to the server. The
# public GitHub repository is not where unpublished work goes, so without
# this the commits since the last push would live on this Mac only.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
if git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
  bundle="$(mktemp -t rucai-bundle)"
  if git -C "$REPO" bundle create "$bundle" --all >/dev/null 2>&1 \
      && rsync -a -e "ssh -p $PORT -o BatchMode=yes -o ConnectTimeout=20 -o ControlMaster=no -o ControlPath=none" \
           "$bundle" "$SERVER:rucai-backups/git/RUCAI-latest.bundle"; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] git history sent: $(git -C "$REPO" rev-list --all --count) commits"
  else
    notify "Kunne ikke sende git-historikken til dmlbeast. Se $DEST/pull.log"
  fi
  rm -f "${bundle:?}"
fi
