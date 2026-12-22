#!/bin/bash
set -euo pipefail
base=/scratch/gpfs/CSD/manaurer/pr1168-performance
# Only start the supplemental work after the sequential build/measurement series.
deadline=$((SECONDS+28800))
while [ ! -s "$base/v09-v10-comparison.json" ]; do
  if (( SECONDS > deadline )); then echo 'Primary series did not finish within eight hours' >&2; exit 1; fi
  sleep 30
done
last_job=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[-1]["job"])' "$base/v09-v10-results.json")
while squeue -h -j "$last_job" | grep -q .; do sleep 10; done
bash "$base/finish_validation.sh"
touch "$base/ALL_VALIDATION_COMPLETED"
