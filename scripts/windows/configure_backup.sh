#!/usr/bin/env bash
# Called by setup-windows.ps1. JINEEEI_BACKUP arrives from Windows via WSLENV (/p = path
# translated to /mnt/c/...). Writes BACKUP_COPY_TO into .env, safely quoted for paths with spaces.
set -euo pipefail
dir="${JINEEEI_BACKUP:?JINEEEI_BACKUP not passed in}"
env=/opt/jineeei/.env
sed -i '/^BACKUP_COPY_TO=/d' "$env"
printf 'BACKUP_COPY_TO=%q\n' "$dir" >> "$env"
mkdir -p "$dir"
test -w "$dir"
echo "BACKUP_COPY_TO=$dir"
