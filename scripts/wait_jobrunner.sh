#!/usr/bin/env bash
# Called by update.sh before it restarts jineeei-jobrunner: never restart the runner while a job is running (the job would be killed halfway).
# Waits until the runner is idle (up to WAIT_MAX_SECONDS, default 30 minutes), printing what it waits for; then update.sh restarts the runner.
# A job that is still running when the wait gives up is stopped by the restart and queued again once by the runner (jobqueue.recover).
#
# JOBRUNNER_STATUS_CMD prints one line per running job (nothing when idle); the default asks the database through `jineeei jobs-running`.
# Tests set JOBRUNNER_STATUS_CMD, WAIT_MAX_SECONDS and WAIT_POLL_SECONDS.
set -uo pipefail

APP_DIR=${APP_DIR:-/opt/jineeei}
STATUS_CMD=${JOBRUNNER_STATUS_CMD:-"sudo -u jineeei $APP_DIR/.venv/bin/jineeei jobs-running"}
MAX=${WAIT_MAX_SECONDS:-1800}
POLL=${WAIT_POLL_SECONDS:-10}

running_now() { bash -c "$STATUS_CMD" 2>/dev/null; }

waited=0
seen=""
last=""
while :; do
    now=$(running_now) || now=""
    if [ -z "$now" ]; then
        if [ -n "$seen" ]; then
            echo "job runner is idle now (waited $((waited / 60)) min $((waited % 60)) s for: $seen)"
        else
            echo "job runner is idle: restarting it now"
        fi
        exit 0
    fi
    names=$(printf '%s\n' "$now" | sed 's/ (running [0-9]* min)$//' | paste -sd, -)
    case ",$seen," in *",$names,"*) ;; *) seen="${seen:+$seen, }$names" ;; esac
    if [ "$now" != "$last" ] || [ $((waited % 60)) -lt "$POLL" ]; then
        echo "waiting for the job runner to finish (${waited}s of at most ${MAX}s): $(printf '%s\n' "$now" | paste -sd';' -)"
        last="$now"
    fi
    if [ "$waited" -ge "$MAX" ]; then
        echo "gave up after $((MAX / 60)) min: still running: $names. Restarting anyway; the runner queues that job again once."
        exit 0
    fi
    sleep "$POLL"
    waited=$((waited + POLL))
done
