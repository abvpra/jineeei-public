#!/usr/bin/env bash
# One-time server setup for Project Jineeei (Ubuntu 22.04 / 24.04).
# Usage (as a sudo-capable user):
#   curl -fsSLO <raw url of this file>   (or copy it over with scp)
#   sudo bash setup_server.sh git@github.com:<owner>/<repo>.git
set -euo pipefail

REPO_URL="${1:?usage: setup_server.sh <git repo url>}"
APP_DIR=/opt/jineeei
APP_USER=jineeei

echo "==> packages"
apt-get update -qq
apt-get install -y -qq git python3 python3-venv python3-pip docker.io docker-compose-v2 postgresql-client

echo "==> timezone (logs and dates in IST)"
timedatectl set-timezone Asia/Kolkata 2>/dev/null || ln -sf /usr/share/zoneinfo/Asia/Kolkata /etc/localtime

echo "==> service user"
id "$APP_USER" >/dev/null 2>&1 || useradd --system --create-home --home-dir /var/lib/jineeei --shell /usr/sbin/nologin "$APP_USER"
usermod -aG docker "$APP_USER"

echo "==> read-only deploy key"
KEY=/var/lib/jineeei/.ssh/id_ed25519
if [ ! -f "$KEY" ]; then
    sudo -u "$APP_USER" mkdir -p -m 700 /var/lib/jineeei/.ssh
    sudo -u "$APP_USER" ssh-keygen -q -t ed25519 -N "" -C "jineeei-server" -f "$KEY"
    sudo -u "$APP_USER" bash -c "ssh-keyscan -t ed25519 github.com >> /var/lib/jineeei/.ssh/known_hosts 2>/dev/null"
fi
echo "    Add this as a READ-ONLY deploy key (repo > Settings > Deploy keys):"
cat "$KEY.pub"
read -r -p "    Press Enter once added... " _

echo "==> code"
install -d -o "$APP_USER" -g "$APP_USER" "$APP_DIR"
if [ ! -d "$APP_DIR/.git" ]; then
    sudo -u "$APP_USER" git clone "$REPO_URL" "$APP_DIR"
fi

echo "==> .env"
if [ ! -f "$APP_DIR/.env" ]; then
    cp "$APP_DIR/.env.example" "$APP_DIR/.env"
    pw=$(openssl rand -hex 16); gpw=$(openssl rand -hex 16); ro=$(openssl rand -hex 16)
    sed -i "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$pw|; \
            s|^DATABASE_URL=.*|DATABASE_URL=postgresql://jineeei:$pw@127.0.0.1:5432/jineeei|; \
            s|^GRAFANA_ADMIN_PASSWORD=.*|GRAFANA_ADMIN_PASSWORD=$gpw|; \
            s|^GRAFANA_DB_PASSWORD=.*|GRAFANA_DB_PASSWORD=$ro|" "$APP_DIR/.env"
    echo "    generated passwords; Grafana admin password is in $APP_DIR/.env"
fi
chown "$APP_USER:$APP_USER" "$APP_DIR/.env"; chmod 600 "$APP_DIR/.env"

echo "==> database + grafana"
(cd "$APP_DIR" && sudo -u "$APP_USER" docker compose --env-file .env up -d)
for _ in $(seq 30); do
    (cd "$APP_DIR" && docker compose exec -T db pg_isready -U jineeei -d jineeei >/dev/null 2>&1) && break
    sleep 2
done

echo "==> python env"
sudo -u "$APP_USER" python3 -m venv "$APP_DIR/.venv"
sudo -u "$APP_USER" "$APP_DIR/.venv/bin/pip" install -q --upgrade pip
sudo -u "$APP_USER" "$APP_DIR/.venv/bin/pip" install -q -e "$APP_DIR"

echo "==> schema + reference data"
sudo -u "$APP_USER" bash -c "cd $APP_DIR && .venv/bin/jineeei migrate"
sudo -u "$APP_USER" bash -c "cd $APP_DIR && .venv/bin/jineeei reference" || \
    echo "    reference fetch failed (NSE may be blocking this IP); retry later: jineeei reference"

echo "==> systemd timers"
cp "$APP_DIR"/deploy/systemd/jineeei-*.{service,timer} /etc/systemd/system/
systemctl daemon-reload
install -d -o "$APP_USER" -g "$APP_USER" -m 750 /var/backups/jineeei /var/lib/jineeei/reports
systemctl enable --now jineeei-in-collect.timer jineeei-in-process.timer jineeei-us-collect.timer jineeei-us-process.timer jineeei-reference.timer jineeei-backup.timer jineeei-fundamentals.timer jineeei-trickle.timer jineeei-heartbeat.timer jineeei-advice-scorecard.timer jineeei-world.timer jineeei-weekly.timer jineeei-catchup.timer
systemctl enable --now jineeei-jobrunner.service jineeei-web.service
systemctl list-timers 'jineeei-*' --no-pager

cat <<EOF

Done. Next:
  1. Put ALPACA_KEY_ID / ALPACA_SECRET_KEY and TELEGRAM_* into $APP_DIR/.env
  2. Backfill (see README): sudo -u $APP_USER $APP_DIR/.venv/bin/jineeei nse-eod --from 2021-01-01
  3. Dashboard: http://localhost:8080 (on a remote server: ssh -L 8080:127.0.0.1:8080 <you>@<server>)
EOF
