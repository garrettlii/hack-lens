#!/bin/bash
# Runs the whole experiment unattended: self-test, data check, wait for other GPU jobs, judge, report.
# Safe to rerun: finished votes are kept. Extra arguments go to `all`, e.g.  bash access_levels/go.sh --ignore 1234
cd "$(dirname "$0")/.." || exit 1
mkdir -p access_levels/out
# --no-sync: never change an environment another job may be using
RUN="uv run --no-sync python access_levels/access_levels.py"
AWAKE=""; command -v caffeinate > /dev/null && AWAKE="caffeinate -i"
{ $RUN selftest && $AWAKE $RUN all "$@"; } >> access_levels/out/log.txt 2>&1
code=$?
[ $code -ne 0 ] && ! grep -q FAILED access_levels/out/STATUS 2> /dev/null && echo "FAILED before starting (exit $code); see log.txt" > access_levels/out/STATUS
tail -40 access_levels/out/log.txt
exit $code
