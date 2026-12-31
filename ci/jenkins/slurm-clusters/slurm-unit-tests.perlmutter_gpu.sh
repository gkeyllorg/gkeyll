#!/bin/bash -l
# Perlmutter GPU unit-test payload for the shared Slurm Pipeline.
#
# This script deliberately has no #SBATCH directives. The trusted Jenkins
# pipeline owns the resource request, while this script owns only the runtime
# environment and the test command.
set -euo pipefail

# Jenkins supplies the shared output directory and selected checkout.
: "${CI_WORKSPACE:?CI_WORKSPACE must name the shared Jenkins workspace}"
: "${CI_UNIT_DIR:?CI_UNIT_DIR must name the selected checkout}"

: "${CI_UNIT_LABEL:?CI_UNIT_LABEL must be candidate or baseline}"
cd "$CI_UNIT_DIR"

# Load the build environment explicitly in this batch shell.
. machines/module_load.perlmutter-gpu.sh
. "$CI_TRUSTED_DIR/ci/jenkins/slurm-runtime-env.sh"
ci_runtime_activate "${CI_UNIT_DIR%/gkeyll}"
# Add site-specific module unloads or runtime exports here, before launching tests.

export SLURM_CPU_BIND=cores
# Run the unit suite and write per-test results for the Jenkins report.
started="$(date +%s)"
GKYL_UNIT_RESULTS="$CI_WORKSPACE/$CI_UNIT_LABEL-unit-results.txt" srun --ntasks=1 --cpus-per-task="${CI_SLURM_CPUS_PER_TASK:-32}" --gpus-per-task="${CI_SLURM_GPUS_PER_TASK:-1}" --cpu-bind=cores --export=ALL python3 -I "$CI_TRUSTED_DIR/ci/jenkins/github_report.py" observe --root "${CI_UNIT_DIR%/gkeyll}" --step unit-test --workers 1 -- make unit-run
# Save elapsed time alongside the test results.
elapsed="$(( $(date +%s) - started ))"
printf '%s\n' "$elapsed" > "$CI_WORKSPACE/$CI_UNIT_LABEL-unit-test-seconds.txt"
echo "Unit-test runtime: $elapsed seconds"
