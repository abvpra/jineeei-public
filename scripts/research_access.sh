#!/usr/bin/env bash
# Gives a Linux user read-only database access for notebooks and analysis.
# Creates (or re-passwords) the `research_ro` role, which can SELECT every table but change
# nothing, and writes its connection URL to ~<user>/.config/jineeei/research.env (mode 600).
# Usage (as root):  bash /opt/jineeei/scripts/research_access.sh <linux-user>
set -euo pipefail
USER_NAME="${1:?usage: research_access.sh <linux-user>}"
APP_DIR="${APP_DIR:-/opt/jineeei}"
PW=$(openssl rand -hex 16)

docker compose -f "$APP_DIR/docker-compose.yml" --env-file "$APP_DIR/.env" exec -T db \
    psql -v ON_ERROR_STOP=1 -U jineeei -d jineeei <<SQL
DO \$\$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'research_ro') THEN
    CREATE ROLE research_ro LOGIN;
  END IF;
END \$\$;
ALTER ROLE research_ro PASSWORD '$PW';
ALTER ROLE research_ro SET default_transaction_read_only = on;
GRANT CONNECT ON DATABASE jineeei TO research_ro;
GRANT USAGE ON SCHEMA public TO research_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO research_ro;
ALTER DEFAULT PRIVILEGES FOR ROLE jineeei IN SCHEMA public GRANT SELECT ON TABLES TO research_ro;
SQL

HOME_DIR=$(getent passwd "$USER_NAME" | cut -d: -f6)
install -d -m 700 -o "$USER_NAME" -g "$USER_NAME" "$HOME_DIR/.config" "$HOME_DIR/.config/jineeei"
umask 077
printf 'RESEARCH_DATABASE_URL=postgresql://research_ro:%s@127.0.0.1:5432/jineeei\n' "$PW" \
    > "$HOME_DIR/.config/jineeei/research.env"
chown "$USER_NAME:$USER_NAME" "$HOME_DIR/.config/jineeei/research.env"
echo "read-only access written to $HOME_DIR/.config/jineeei/research.env"
