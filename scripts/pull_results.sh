#!/usr/bin/env bash
# Copy experiment results from the GPU box to this laptop (run from the repo root in Git Bash).
#
#   bash scripts/pull_results.sh PORT HOST            # new/changed files since the last pull, without PNGs
#   bash scripts/pull_results.sh PORT HOST --light    # only CSV/JSON/MD/LOG/HTML (seconds; use while a run is going)
#   bash scripts/pull_results.sh PORT HOST --png      # also lossless PNGs
#   bash scripts/pull_results.sh PORT HOST --all      # everything, ignoring the last-pull time
#
# Results land in outputs/experiments/ (same layout as on the box). Open <exp>/viewer.html in a browser.
set -euo pipefail
PORT=$1; HOST=$2; shift 2
KEY=${SFD_SSH_KEY:-~/.ssh/vastai_ed25519}
STAMP=outputs/experiments/.last_pull
mkdir -p outputs/experiments
MODE=default; PNG=0; ALL=0
for a in "$@"; do case $a in --light) MODE=light;; --png) PNG=1;; --all) ALL=1;; esac; done

SINCE=""
if [ $ALL -eq 0 ] && [ -f "$STAMP" ]; then SINCE="-newermt @$(( $(cat "$STAMP") - 120 ))"; fi
FILTER=""
[ $MODE = light ] && FILTER='\( -name "*.csv" -o -name "*.json" -o -name "*.md" -o -name "*.log" -o -name "*.html" \)'
NOPNG=""
[ $PNG -eq 0 ] && NOPNG='-not -path "*/png/*"'
NOW=$(date +%s)

REMOTE="cd /root/sfd && find outputs/experiments -type f $SINCE $NOPNG $FILTER -print0 | tar --null -czf - -T -"
ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=accept-new "root@$HOST" "$REMOTE" | tar -xzf - -C .
[ $MODE = light ] || echo "$NOW" > "$STAMP"  # a --light pull skips images, so it must not move the stamp
echo "pulled into outputs/experiments/:"
ls -1 outputs/experiments | grep -v '^_' || true
# Rebuild viewers locally so they match the pulled files.
for d in outputs/experiments/*/; do
  [ -f "$d/results.csv" ] && [ -f "$d/config.json" ] && .venv/Scripts/python.exe scripts/make_viewer.py "$d" >/dev/null 2>&1 || true
done
