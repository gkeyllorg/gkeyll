#!/usr/bin/env bash
# Shared build operation. A site's build Slurm script may prepare its environment
# and then invoke this helper; the helper never chooses a process launcher.
set -euo pipefail
if [[ "${1:-}" != --guarded ]]; then
    : "${CI_BUILD_SOURCE:?}" "${SLURM_CI_ENV_SCRIPT:?}"
    cd "$CI_BUILD_SOURCE"
    . "$SLURM_CI_ENV_SCRIPT"
    exec python3 "$CI_TRUSTED_DIR/ci/jenkins/process_guard.py" --expected-parent "$PPID" -- bash "$0" --guarded
fi
shift
export GKYL_PROCESS_GUARD="$CI_TRUSTED_DIR/ci/jenkins/process_guard.py"
: "${CI_BUILD_SOURCE:?}" "${CI_BUILD_PREFIX:?}" "${CI_BUILD_ACTION:?}" "${CI_WORKSPACE:?}" \
  "${CI_BUILD_LABEL:?}" "${SLURM_CI_ENV_SCRIPT:?}"
cd "$CI_BUILD_SOURCE"
export PREFIX="$CI_BUILD_PREFIX"
. "$SLURM_CI_ENV_SCRIPT"
if [[ "$CI_BUILD_ACTION" == deps && -n "${GKEYLL_CI_ROOT:-}" ]]; then
    : "${CI_CACHE_PLATFORM:?}" "${SLURM_CI_MKDEPS_SCRIPT:?}" "${SLURM_CI_CONFIGURE_SCRIPT:?}"
    export GKEYLL_CI_SOURCE="$CI_BUILD_SOURCE"
    export GKEYLL_CI_ADAS_TOOL="$CI_TRUSTED_DIR/ci/jenkins/adas_cache.py"
    export GKEYLL_CI_ADAS_CACHE_ROOT="$GKEYLL_CI_ROOT/adas-cache"
    export GKEYLL_CI_ADAS_REPORT="$CI_WORKSPACE/ci-$CI_BUILD_LABEL-adas-cache.txt"
fi
if [[ -f "${CI_BUILD_SOURCE%/gkeyll}/dependencies/env.sh" ]]; then
    . "${CI_BUILD_SOURCE%/gkeyll}/dependencies/env.sh"
fi
if [[ -n "${GKEYLL_CI_ROOT:-}" && ( "$CI_BUILD_ACTION" == deps || "$CI_BUILD_ACTION" == configure ) ]]; then
    : "${CI_CACHE_PLATFORM:?}" "${SLURM_CI_MKDEPS_SCRIPT:?}" "${SLURM_CI_CONFIGURE_SCRIPT:?}"
    cache_args=(--source "$CI_BUILD_SOURCE" --root "$GKEYLL_CI_ROOT/dependency-cache"
        --platform "$CI_CACHE_PLATFORM" --mkdeps "$SLURM_CI_MKDEPS_SCRIPT"
        --configure "$SLURM_CI_CONFIGURE_SCRIPT" --environment-script "$SLURM_CI_ENV_SCRIPT"
        --profile-script "ci/jenkins/slurm-clusters/slurm_ci_profile_${GKEYLL_CI_CLUSTER:?}.sh"
        --driver-script ci/jenkins/slurm-build.sh
        --trusted-root "$CI_TRUSTED_DIR"
        --prefix "$CI_BUILD_PREFIX" --report "$CI_WORKSPACE/ci-$CI_BUILD_LABEL-dependency-cache.txt")
fi
metric=''
case "$CI_BUILD_ACTION" in
    deps)
        if [[ -z "${GKEYLL_CI_ROOT:-}" ]]; then
            bash "$SLURM_CI_MKDEPS_SCRIPT"
        else
        if python3 "$CI_TRUSTED_DIR/ci/jenkins/dependency_cache.py" use "${cache_args[@]}"; then
            :
        else
            status=$?
            if [[ "$status" == 3 ]]; then bash "$SLURM_CI_MKDEPS_SCRIPT"; else exit "$status"; fi
        fi
        fi
        ;;
    configure)
        if [[ ! -f ci-dependency-env.txt ]]; then bash "$SLURM_CI_CONFIGURE_SCRIPT"; fi
        if [[ "$CI_BUILD_LABEL" == baseline && -n "${GKEYLL_CI_ROOT:-}" ]] &&
           grep -qx 'status=miss' "$CI_WORKSPACE/ci-baseline-dependency-cache.txt"; then
            if ! python3 "$CI_TRUSTED_DIR/ci/jenkins/dependency_cache.py" publish "${cache_args[@]}"; then
                echo 'WARNING: dependency cache publication failed; baseline build remains local' >&2
            fi
        fi
        if grep -Eq '^[[:space:]]*CC[[:space:]]*=[[:space:]]*(nvcc|nvc)([[:space:]]|$)' config.mak; then
            # Apply strict FP to both candidate and baseline GPU builds.
            printf '\nUSE_STRICT_FP=1\nUSE_DETERMINISTIC_REDUCTIONS_GPU=1\n' >> config.mak
        fi
        ;;
    unit|install)
        started="$(date +%s)"
        step="$CI_BUILD_ACTION"
        [[ "$step" != unit ]] || step=unit-build
        python3 -I "$CI_TRUSTED_DIR/ci/jenkins/github_report.py" observe \
            --root "${CI_BUILD_SOURCE%/gkeyll}" --step "$step" --workers "$SLURM_CI_BUILD_JOBS" \
            -- make -j"$SLURM_CI_BUILD_JOBS" "$CI_BUILD_ACTION"
        if [[ "$CI_BUILD_ACTION" == unit ]]; then metric=unit-build; else metric=install; fi
        ;;
    serial-compile|parallel-compile)
        driver="$CI_BUILD_PREFIX/gkeyll/bin/gkeyll"
        configure_args=(--source-dir "$CI_BUILD_SOURCE" --prefix "$CI_BUILD_PREFIX")
        run_args=(-c)
        if [[ "$CI_BUILD_ACTION" == parallel-compile ]]; then
            configure_args+=(--results-subdir parallel-c-4 --mpiexec "$SLURM_CI_MPIEXEC" --mpi-args "${SLURM_CI_MPI_ARGS:-}")
            run_args+=(--parallel)
        fi
        run_args+=(--jobs "$SLURM_CI_BUILD_JOBS")
        "$driver" runregression configure "${configure_args[@]}"
        started="$(date +%s)"
        python3 -I "$CI_TRUSTED_DIR/ci/jenkins/github_report.py" observe \
            --root "${CI_BUILD_SOURCE%/gkeyll}" --step "$CI_BUILD_ACTION" --workers "$SLURM_CI_BUILD_JOBS" \
            --mpi "$SLURM_CI_MPIEXEC" -- "$driver" runregression -v run "${run_args[@]}" compile
        metric="${CI_BUILD_ACTION%-compile}-c-compile"
        ;;
    *) echo "Unknown build action: $CI_BUILD_ACTION" >&2; exit 2 ;;
esac
if [[ -n "$metric" ]]; then
    elapsed="$(( $(date +%s) - started ))"
    printf '%s\n' "$elapsed" > "$CI_WORKSPACE/$CI_BUILD_LABEL-$metric-seconds.txt"
    echo "$CI_BUILD_LABEL $CI_BUILD_ACTION: $elapsed seconds"
fi
