#!/usr/bin/env bash
# Pull the latest code Claude pushed and apply it. Run on the server:  sudo bash /opt/jineeei/scripts/update.sh
#
# Everything is inside main(): bash parses the whole function before running it, so `git pull`
# replacing this file mid-run can't make bash execute half-old, half-new lines. After pulling,
# the script re-runs itself so the newly pulled version does the rest.
set -euo pipefail

main() {
    local APP_DIR=/opt/jineeei
    cd "$APP_DIR"

    if [ "${1:-}" != "--after-pull" ]; then
        sudo -u jineeei git pull --ff-only
        exec bash "$APP_DIR/scripts/update.sh" --after-pull
    fi

    sudo -u jineeei .venv/bin/pip install -q -e ".[ml,groww]"   # groww: Groww's SDK for the live WebSocket feed (groww.live = true)
    sudo -u jineeei .venv/bin/jineeei migrate
    install -d -o jineeei -g jineeei -m 750 /var/lib/jineeei/reports
    install -d -o jineeei -g jineeei -m 700 /var/lib/jineeei/groww   # the Groww session token (files are chmod 600)
    if [ -n "$(find "$APP_DIR/.env" -perm /077 2>/dev/null)" ]; then
        echo "WARNING: $APP_DIR/.env can be read by other users; it holds broker secrets. Run: sudo chmod 600 $APP_DIR/.env"
    fi

    # the old single "daily" timers are replaced by collect + process timers per market
    systemctl disable --now jineeei-in.timer jineeei-us.timer >/dev/null 2>&1 || true
    rm -f /etc/systemd/system/jineeei-{in,us}.{service,timer}
    # the world study is part of the weekly chain now
    systemctl disable --now jineeei-world-study.timer >/dev/null 2>&1 || true
    rm -f /etc/systemd/system/jineeei-world-study.{service,timer}
    cp deploy/systemd/jineeei-*.{service,timer} /etc/systemd/system/
    systemctl daemon-reload
    systemctl enable jineeei-in-collect.timer jineeei-in-process.timer jineeei-us-collect.timer jineeei-us-process.timer jineeei-reference.timer jineeei-backup.timer jineeei-fundamentals.timer jineeei-trickle.timer jineeei-trades-watch-in.timer jineeei-trades-watch-us.timer jineeei-trades-morning-in.timer jineeei-trades-morning-us.timer jineeei-news-extract-in.timer jineeei-news-morning-in.timer jineeei-catalyst-intraday-freeze-in.timer jineeei-catalyst-intraday-score-in.timer jineeei-groww-feed.timer jineeei-groww-snapshot.timer jineeei-groww-bars.timer jineeei-heartbeat.timer jineeei-advice-scorecard.timer jineeei-world.timer jineeei-weekly.timer jineeei-fortnightly.timer jineeei-catchup.timer >/dev/null 2>&1
    systemctl restart jineeei-in-collect.timer jineeei-in-process.timer jineeei-us-collect.timer jineeei-us-process.timer jineeei-reference.timer jineeei-backup.timer \
        jineeei-fundamentals.timer jineeei-trickle.timer jineeei-trades-watch-in.timer jineeei-trades-watch-us.timer jineeei-trades-morning-in.timer jineeei-trades-morning-us.timer jineeei-news-extract-in.timer jineeei-news-morning-in.timer jineeei-catalyst-intraday-freeze-in.timer jineeei-catalyst-intraday-score-in.timer \
        jineeei-groww-feed.timer jineeei-groww-snapshot.timer jineeei-groww-bars.timer jineeei-heartbeat.timer jineeei-advice-scorecard.timer jineeei-world.timer jineeei-weekly.timer jineeei-fortnightly.timer jineeei-catchup.timer
    sudo -u jineeei docker compose --env-file .env up -d

    # Groww live: fetch the catalyst day-1 minute history in the background (only what is missing; does nothing with groww.live off)
    systemctl start --no-block jineeei-news-minute-backfill.service || true

    # the AI manager's six timers (paper only): once the owner has enabled any of them, every update keeps all six enabled and running (the US review
    # timer was once left disabled); before that they stay off and the update says so
    MGR_TIMERS="jineeei-manager-in.timer jineeei-manager-us.timer jineeei-manager-review-in.timer jineeei-manager-review-us.timer jineeei-manager-settle-in.timer jineeei-manager-settle-us.timer jineeei-manager-requests.timer jineeei-manager-size-in.timer jineeei-manager-size-us.timer jineeei-manager-retry-in.timer jineeei-manager-retry-us.timer jineeei-manager-watch-in.timer jineeei-manager-watch-us.timer"
    if id jmanager >/dev/null 2>&1; then
        if systemctl is-enabled $MGR_TIMERS 2>/dev/null | grep -qx enabled; then
            # shellcheck disable=SC2086
            systemctl enable --now $MGR_TIMERS >/dev/null 2>&1 || echo "WARNING: could not enable the manager timers: run 'jineeei manager-doctor'"
            systemctl list-timers 'jineeei-manager-*' --no-pager | head -12
        else
            echo "NOTE: the AI manager timers are not enabled: sudo systemctl enable --now $MGR_TIMERS"
        fi
    fi

    systemctl enable jineeei-jobrunner.service jineeei-web.service >/dev/null 2>&1
    systemctl restart jineeei-web.service
    # never restart the job runner while a job is running: wait for it (up to 30 minutes, showing what runs), then restart
    bash "$APP_DIR/scripts/wait_jobrunner.sh"
    systemctl restart jineeei-jobrunner.service
    for _ in $(seq 30); do
        curl -fs -o /dev/null http://127.0.0.1:8080/ && break
        sleep 1
    done
    if curl -fs -o /dev/null http://127.0.0.1:8080/; then
        echo "updated to $(sudo -u jineeei git -C "$APP_DIR" rev-parse --short HEAD) — dashboard: http://localhost:8080"
    else
        echo "updated to $(sudo -u jineeei git -C "$APP_DIR" rev-parse --short HEAD), but the dashboard did not start:" >&2
        journalctl -u jineeei-web -n 30 --no-pager >&2 || true
        exit 1
    fi
}

main "$@"
