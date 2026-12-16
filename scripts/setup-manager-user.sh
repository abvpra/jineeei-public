#!/usr/bin/env bash
# One-time sandbox setup for the AI manager ("Jineeei trades", TASK 2). Paper only. Run as root on HORCRUX from the repo checkout:
#   sudo bash scripts/setup-manager-user.sh
# Idempotent: run it again after `update.sh` pulls a new version of the manager files. It does NOT enable the timers: do that after
# `jineeei manager-doctor` passes (docs/builds / the build note has the steps).
#
# What it sets up
#   * system user `jmanager`: no sudo, no privileged groups, locked password, own home /home/jmanager (mode 0700). It cannot read /opt/jineeei
#     (repo, .env) or /var/lib/jineeei.
#   * /opt/jineeei-manager (root-owned): the three stdlib files jmanager runs (mcp_server.py serves four tools: get_brief, get_stock, get_stocks, submit_paper_orders) (mcp_server.py, exec_claude.py, transcript.py), the pinned Claude Code
#     version file, the firewall rules and bin/manager-prepare, bin/manager-finish (root-side steps; they take only a market and a trigger).
#   * Claude Code, pinned to $CLAUDE_CODE_VERSION (npm, global). Auto-update is off (DISABLE_AUTOUPDATER in the run's environment).
#   * tinyproxy on 127.0.0.1:8888 with a domain allowlist (api.anthropic.com, console.anthropic.com, platform.claude.com, claude.ai).
#   * egress filter for uid jmanager: loopback 8888 (proxy) and 8080 (API) only; the rest is logged and dropped (nftables, else iptables owner match).
#   * MANAGER_TOKEN_KEY in /opt/jineeei/.env (generated if missing; the web server and the root-side prepare step hold it, jmanager never does).
#   * the systemd units (copied, not enabled).
set -euo pipefail

CLAUDE_CODE_VERSION="${CLAUDE_CODE_VERSION:-2.1.332}"   # the pinned version; change it here, on purpose, after trying a new one
APP_DIR=/opt/jineeei
APP_USER=jineeei
MGR_USER=jmanager
MGR_HOME=/home/jmanager
INSTALL=/opt/jineeei-manager
REPO="$(cd "$(dirname "$0")/.." && pwd)"

[[ $EUID -eq 0 ]] || { echo "run as root: sudo bash scripts/setup-manager-user.sh" >&2; exit 1; }
[[ -f "$REPO/src/jineeei/manager/mcp_server.py" ]] || { echo "run it from the repo checkout (src/jineeei/manager not found)" >&2; exit 1; }
id "$APP_USER" >/dev/null 2>&1 || { echo "user $APP_USER does not exist: run setup_server.sh first" >&2; exit 1; }

echo "==> packages (tinyproxy, nftables)"
apt-get update -qq
apt-get install -y -qq tinyproxy nftables iptables util-linux openssl
if ! command -v node >/dev/null 2>&1 || [[ "$(node -p 'process.versions.node.split(".")[0]')" -lt 18 ]]; then
  echo "Node.js 18+ is needed for Claude Code. Install it (nodejs.org or NodeSource), then run this script again." >&2
  exit 1
fi
command -v npm >/dev/null 2>&1 || apt-get install -y -qq npm

echo "==> user $MGR_USER (no sudo, locked password, private home)"
id "$MGR_USER" >/dev/null 2>&1 || useradd --create-home --home-dir "$MGR_HOME" --shell /bin/bash --user-group "$MGR_USER"
passwd -l "$MGR_USER" >/dev/null
for g in sudo wheel admin docker adm "$APP_USER"; do
  id -nG "$MGR_USER" | tr ' ' '\n' | grep -qx "$g" && gpasswd -d "$MGR_USER" "$g" >/dev/null || true
done
chmod 0700 "$MGR_HOME"
rm -f "/etc/sudoers.d/$MGR_USER"
# the repo, the .env and the data directory are not for other users
chmod o-rwx "$APP_DIR" "$APP_DIR/.env" /var/lib/jineeei 2>/dev/null || true

echo "==> Claude Code $CLAUDE_CODE_VERSION"
npm install -g --no-fund --no-audit "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}"

echo "==> $INSTALL (root-owned)"
install -d -o root -g root -m 0755 "$INSTALL" "$INSTALL/bin"
for f in mcp_server.py exec_claude.py transcript.py; do
  install -o root -g root -m 0755 "$REPO/src/jineeei/manager/$f" "$INSTALL/$f"
done
install -o root -g root -m 0644 "$REPO/deploy/manager/jineeei-manager.nft" "$INSTALL/jineeei-manager.nft"
for f in manager-prepare manager-finish manager-firewall manager-requests; do
  install -o root -g root -m 0755 "$REPO/deploy/manager/$f" "$INSTALL/bin/$f"
done
echo "==> the installed MCP server's tool list (what the manager can call; the run's allow list in runner.py must match)"
TOOLS="$(printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}' '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  | env -i PATH="$PATH" python3 "$INSTALL/mcp_server.py" | python3 -c 'import json,sys
for line in sys.stdin:
    r = json.loads(line)
    if r.get("id") == 2:
        print(" ".join(t["name"] for t in r["result"]["tools"]))')"
echo "tools: $TOOLS"
for t in get_brief get_stock get_stocks submit_paper_orders; do
  case " $TOOLS " in *" $t "*) ;; *) echo "the installed MCP server has no tool $t: fix the install, then run this again" >&2; exit 1 ;; esac
done
echo "$CLAUDE_CODE_VERSION" > "$INSTALL/CLAUDE_CODE_VERSION"
chmod 0644 "$INSTALL/CLAUDE_CODE_VERSION"
install -o root -g root -m 0644 "$REPO/deploy/manager/jineeei-manager-tmpfiles.conf" /etc/tmpfiles.d/jineeei-manager.conf
systemd-tmpfiles --create /etc/tmpfiles.d/jineeei-manager.conf

echo "==> tinyproxy (allowlist, loopback only)"
install -d -o tinyproxy -g tinyproxy -m 0755 /var/log/tinyproxy
[[ -f /etc/tinyproxy/tinyproxy.conf && ! -f /etc/tinyproxy/tinyproxy.conf.orig ]] && cp /etc/tinyproxy/tinyproxy.conf /etc/tinyproxy/tinyproxy.conf.orig
install -o root -g root -m 0644 "$REPO/deploy/manager/tinyproxy-jineeei-manager.conf" /etc/tinyproxy/tinyproxy.conf
install -o root -g root -m 0644 "$REPO/deploy/manager/jineeei-manager-allow.txt" /etc/tinyproxy/jineeei-manager-allow.txt
systemctl enable tinyproxy >/dev/null 2>&1 || true
systemctl restart tinyproxy

echo "==> egress filter"
install -o root -g root -m 0644 "$REPO/deploy/manager/jineeei-manager-firewall.service" /etc/systemd/system/jineeei-manager-firewall.service
systemctl daemon-reload
systemctl enable jineeei-manager-firewall.service >/dev/null 2>&1
systemctl restart jineeei-manager-firewall.service

echo "==> MANAGER_TOKEN_KEY"
if grep -qE '^[[:space:]]*MANAGER_TOKEN_KEY=.{16,}' "$APP_DIR/.env" 2>/dev/null; then
  echo "already set"
else
  printf '\nMANAGER_TOKEN_KEY=%s\n' "$(openssl rand -hex 32)" >> "$APP_DIR/.env"
  echo "generated and added to $APP_DIR/.env; restart the dashboard: sudo systemctl restart jineeei-web"
fi

echo "==> systemd units (copied, NOT enabled)"
cp "$REPO"/deploy/systemd/jineeei-manager-*.service "$REPO"/deploy/systemd/jineeei-manager-*.timer /etc/systemd/system/
systemctl daemon-reload

cat <<MSG

Done. Next, once:
  1. sudo systemctl restart jineeei-web        (loads MANAGER_TOKEN_KEY; run update.sh first if migration 0067 is not applied)
  2. sudo -iu $MGR_USER                        then run:  claude   and  /login  with the Pro account (open the link on any browser), then /exit
  3. sudo $APP_DIR/.venv/bin/jineeei manager-doctor      every line must be OK (or a WARN you understand)
  4. sudo systemctl enable --now jineeei-manager-in.timer jineeei-manager-us.timer jineeei-manager-review-in.timer jineeei-manager-review-us.timer jineeei-manager-settle-in.timer jineeei-manager-settle-us.timer jineeei-manager-requests.timer jineeei-manager-size-in.timer jineeei-manager-size-us.timer jineeei-manager-retry-in.timer jineeei-manager-retry-us.timer
Kill switch any time:  jineeei manager-stop --stop   (or enabled = false in config/manager.toml)
MSG
