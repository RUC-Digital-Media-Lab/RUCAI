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
