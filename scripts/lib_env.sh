# Read single settings from $APP_DIR/.env WITHOUT running it as shell code.
# (systemd and docker compose accept `KEY=Some value with spaces`; bash `source` does not.)
# Usage:  envget KEY [default]
envget() {
    local line
    line=$(grep -E "^[[:space:]]*$1=" "${APP_DIR:-/opt/jineeei}/.env" 2>/dev/null | tail -1) || true
    line=${line#*=}
    line=${line%$'\r'}
    case $line in
        \"*\") line=${line#\"}; line=${line%\"} ;;
        \'*\') line=${line#\'}; line=${line%\'} ;;
    esac
    printf '%s' "${line:-${2:-}}"
}
