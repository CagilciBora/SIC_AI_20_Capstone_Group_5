#!/usr/bin/env bash
# Daily data collection. Safe to run several times a day: every collector
# skips what it already has. Output goes to logs/collect_<date>.log.
#
# Every day:  today's weather forecasts (lost for good if a day is missed),
#             the İSKİ page (its daily values reach back only 14 days),
#             the third-party history list.
#             ERA5 weather and the archive of past deterministic forecasts
#             (the forecast needs both up to yesterday).
# A step that fails (the weather service sometimes answers "too many
# requests") is tried once more after two minutes.
# Then:       rebuild the processed tables and today's forecast (app/data/).
set -u
cd "$(dirname "$0")/.."
mkdir -p logs
log="logs/collect_$(date +%F).log"
UV="${UV:-$HOME/.local/bin/uv}"

run() {
    echo "=== $(date '+%F %T') $*" >> "$log"
    "$UV" run python -m "$@" >> "$log" 2>&1 && return
    echo "failed, trying again in two minutes: $*" >> "$log"
    sleep 120
    "$UV" run python -m "$@" >> "$log" 2>&1 || echo "FAILED: $*" >> "$log"
}

run reservoir.collect.forecasts
run reservoir.collect.iski
run reservoir.collect.dolulukorani
run reservoir.collect.open_meteo
run reservoir.collect.previous_runs

# Rebuild the tables and refresh today's forecast and the app data.
run reservoir.clean.build
run reservoir.clean.forecast_archive
run reservoir.forecast
