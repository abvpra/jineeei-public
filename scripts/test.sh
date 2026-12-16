#!/usr/bin/env bash
# Run the tests.
#   scripts/test.sh fast   everyday: skips the 30 `slow` tests (tests/slow_tests.txt), two workers
#   scripts/test.sh full   before a push to main: everything, two workers, then the `serial` tests alone
# Extra arguments go to pytest (for example: scripts/test.sh fast tests/test_range_finder.py -k trips).
# The database tests need JINEEEI_TEST_ADMIN_URL=postgresql://user:pw@127.0.0.1:5432/postgres (without it they are skipped).
# JINEEEI_TEST_FAST=0 runs with the production luck-band draw counts (default 1: at most 60 draws).
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-fast}"
shift || true
workers="${JINEEEI_TEST_WORKERS:-2}"
case "$mode" in
  fast)
    exec python -m pytest -q -p no:cacheprovider -W ignore -n "$workers" -m "not slow" --durations=10 "$@"
    ;;
  full)
    python -m pytest -q -p no:cacheprovider -W ignore -n "$workers" -m "not serial" --durations=15 "$@"
    # tests marked `serial` cannot share the machine with another test run: alone, one process (none are marked yet)
    code=0
    python -m pytest -q -p no:cacheprovider -W ignore -p no:xdist -m serial "$@" || code=$?
    [ "$code" -eq 5 ] && code=0 # 5 = no serial tests collected
    exit "$code"
    ;;
  *)
    echo "usage: scripts/test.sh fast|full [pytest arguments]" >&2
    exit 2
    ;;
esac
