#!/usr/bin/env bash
# Copies the newest local backup to $BACKUP_COPY_TO (e.g. a OneDrive folder under /mnt/c)
# and prunes old copies there. Runs as root (ExecStartPost=+ in jineeei-backup.service)
# because Windows drives mounted in WSL are not writable by the jineeei service user.
set -euo pipefail
APP_DIR="${APP_DIR:-/opt/jineeei}"
. "$APP_DIR/scripts/lib_env.sh"
BACKUP_COPY_TO="$(envget BACKUP_COPY_TO)"
[ -n "$BACKUP_COPY_TO" ] || exit 0
SRC="$(envget BACKUP_DIR /var/backups/jineeei)"
KEEP="$(envget BACKUP_KEEP_DAYS 14)"
newest=$(ls -1t "$SRC"/jineeei-*.dump 2>/dev/null | head -1)
[ -n "$newest" ] || { echo "no local backup to copy"; exit 1; }
mkdir -p "$BACKUP_COPY_TO"
cp "$newest" "$BACKUP_COPY_TO/.$(basename "$newest").partial"
mv "$BACKUP_COPY_TO/.$(basename "$newest").partial" "$BACKUP_COPY_TO/$(basename "$newest")"
find "$BACKUP_COPY_TO" -maxdepth 1 -name 'jineeei-*.dump' -mtime +"$KEEP" -delete
echo "copied $(basename "$newest") to $BACKUP_COPY_TO"
