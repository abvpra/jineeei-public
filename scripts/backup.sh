#!/usr/bin/env bash
# Nightly database backup: compressed pg_dump into $BACKUP_DIR, keeping $BACKUP_KEEP_DAYS days.
# backup_copy.sh then copies it to $BACKUP_COPY_TO (e.g. OneDrive on Windows) if set.
#
# Restore (TimescaleDB needs the pre/post restore calls):
#   docker compose exec -T db psql -U jineeei -d jineeei -c "SELECT timescaledb_pre_restore();"
#   docker compose exec -T db pg_restore -U jineeei -d jineeei --clean --if-exists < <file>.dump
#   docker compose exec -T db psql -U jineeei -d jineeei -c "SELECT timescaledb_post_restore();"
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/jineeei}"
. "$APP_DIR/scripts/lib_env.sh"
BACKUP_DIR="$(envget BACKUP_DIR /var/backups/jineeei)"
KEEP="$(envget BACKUP_KEEP_DAYS 14)"

mkdir -p "$BACKUP_DIR"
out="$BACKUP_DIR/jineeei-$(date +%Y%m%d-%H%M).dump"
tmp="$out.partial"

docker compose -f "$APP_DIR/docker-compose.yml" --env-file "$APP_DIR/.env" \
    exec -T db pg_dump -U jineeei -d jineeei -Fc -Z 6 > "$tmp"

# A valid custom-format dump starts with "PGDMP" and lists its contents.
head -c 5 "$tmp" | grep -q PGDMP
docker compose -f "$APP_DIR/docker-compose.yml" exec -T db pg_restore --list < "$tmp" > /dev/null
mv "$tmp" "$out"

find "$BACKUP_DIR" -maxdepth 1 -name 'jineeei-*.dump' -mtime +"$KEEP" -delete
find "$BACKUP_DIR" -maxdepth 1 -name 'jineeei-*.partial' -delete
echo "backup ok: $out ($(du -h "$out" | cut -f1))"
