#!/usr/bin/env bash
# Source after the site's module setup in each Slurm test payload.
CI_RUNTIME_BASE_LD_LIBRARY_PATH="${LD_LIBRARY_PATH-}"
CI_RUNTIME_BASE_MPI_HOME="${MPI_HOME-}"
CI_RUNTIME_BASE_OPAL_PREFIX="${OPAL_PREFIX-}"
CI_RUNTIME_BASE_MPIEXEC="${MPIEXEC-}"

ci_runtime_activate() {
    local tree="$1" name base
    export LD_LIBRARY_PATH="$CI_RUNTIME_BASE_LD_LIBRARY_PATH"
    for name in MPI_HOME OPAL_PREFIX MPIEXEC; do
        base="CI_RUNTIME_BASE_$name"
        if [[ -n "${!base-}" ]]; then
            export "$name=${!base}"
        else
            unset "$name"
        fi
    done
    unset GKEYLL_CI_DEPENDENCY_ENV
    if [[ -f "$tree/dependencies/env.sh" ]]; then
        . "$tree/dependencies/env.sh"
    fi
}
