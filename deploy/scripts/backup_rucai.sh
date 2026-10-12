#!/usr/bin/env bash
# Nightly backup of RUCAI on dmlbeast: the database and data/ (uploads,
# interview audio, transcripts, articles, logins), kept KEEP_DAYS days.
#
# data/ is snapshotted with rsync --link-dest, so a file that has not changed
# since last night is a hard link, not a second copy. Pull the whole folder
# off the machine with `rsync -aH` to keep it that way.
#
# Run from cron as frede:
#   17 3 * * * $HOME/RUCAI/deploy/scripts/backup_rucai.sh >> $HOME/rucai-backups/nightly/backup.log 2>&1
#
# Restore: see deploy/README.md, "Backup og genskabelse".
set -euo pipefail

APP="${RUCAI_DIR:-$HOME/RUCAI}"
DEST="${RUCAI_BACKUP_DIR:-$HOME/rucai-backups/nightly}"
KEEP_DAYS="${RUCAI_BACKUP_KEEP_DAYS:-14}"
stamp="$(date +%Y%m%d-%H%M%S)"
umask 077
mkdir -p "$DEST"

# The app's own database settings, read the way the app reads them and never
# printed: a password full of "$" survives python-dotenv, not a shell source.
eval "$("$APP/.venv/bin/python" - "$APP/.env" <<'PY'
import shlex, sys
from dotenv import dotenv_values
env = dotenv_values(sys.argv[1])
for key in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD", "DATA_ROOT"):
    print(f"{key}={shlex.quote(env.get(key) or '')}")
PY
)"
DATA_ROOT="${DATA_ROOT:-$APP/data}"

echo "[$stamp] backup starts"

# Database: custom format, compressed; written under a temporary name so a
# half-written dump is never taken for a whole one.
db="$DEST/db-$stamp.dump"
PGPASSWORD="$DB_PASSWORD" pg_dump -Fc -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -f "$db.part"
entries="$(pg_restore --list "$db.part" | grep -c 'TABLE DATA' || true)"
if [ "${entries:-0}" -lt 5 ]; then
  echo "[$stamp] FAILED: the dump lists only ${entries:-0} tables" >&2
  rm -f "$db.part"
  exit 1
fi
mv "$db.part" "$db"

# data/: a dated snapshot, hard-linked to the one before.
snap="$DEST/data-$stamp"
link=()
[ -d "$DEST/data-latest" ] && link=(--link-dest="$DEST/data-latest")
rsync -a --delete "${link[@]}" "$DATA_ROOT/" "$snap/"
ln -sfn "$(basename "$snap")" "$DEST/data-latest"

# The settings needed to bring it back up, secrets included; readable by frede only.
cp "$APP/.env" "$DEST/env-$stamp"

# Keep KEEP_DAYS days. Only names this script writes are ever removed.
find "$DEST" -maxdepth 1 -type f \( -name 'db-*.dump' -o -name 'env-*' \) -mtime +"$KEEP_DAYS" -delete
find "$DEST" -maxdepth 1 -type d -name 'data-2*' -mtime +"$KEEP_DAYS" -print0 | while IFS= read -r -d '' old; do
  rm -rf -- "$old"
done

size_db="$(du -h "$db" | cut -f1)"
echo "$stamp db=$size_db tables=$entries" > "$DEST/LAST_OK"
echo "[$stamp] backup ok: database $size_db ($entries tables), data snapshot $(basename "$snap")"
