#!/bin/bash
# Pause offline lab jobs (pattern $1, default "notes/lab/e1") while an adaptation child (scripts/adapt.py --child) runs, so the
# 15-min adaptation budget is not eaten by GPU contention; resume them otherwise. Run in the background: gpu_yield.sh [pattern]
PAT="${1:-[.]venv/bin/python library/notes/lab/e1}"   # the [.] keeps the pattern from matching this script
while true; do
  if pgrep -f "scripts/adapt.py --child" >/dev/null; then pkill -STOP -f "$PAT"; else pkill -CONT -f "$PAT"; fi
  sleep 3
done
