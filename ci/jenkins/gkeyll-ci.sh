#!/usr/bin/env bash
# Dispatch to the Jenkins client for a locally selected CI platform.

set -euo pipefail

readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

slurm_setup_python() {
    local config='' cluster profile env_script module_name mode config_values
    while (($#)); do
        case "$1" in
            --config)
                (($# >= 2)) || die '--config requires a file'
                config="$2"
                shift
                ;;
            --config=*) config="${1#--config=}" ;;
        esac
        shift
    done
    if [[ -z "$config" ]]; then
        local selected="$HOME/.config/gkeyll/jenkins/slurm.selection.json"
        [[ -f "$selected" ]] || die 'first Slurm setup requires --config'
        config="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["config"])' "$selected")"
    fi
    config="${config/#\~/$HOME}"
    # Source the validated file even when a same-named file exists on PATH.
    [[ "$config" == /* ]] || config="$PWD/$config"
    [[ -f "$config" && ! -L "$config" && -O "$config" ]] || die "invalid Slurm setup configuration: $config"
    mode="$(stat -c %a "$config" 2>/dev/null || stat -f %Lp "$config")"
    (( (8#$mode & 077) == 0 )) || die "Slurm setup configuration must be owner-only: $config"
    # Keep unset distinct from empty, matching setup's environment > config > profile precedence.
    # The trailing marker keeps command substitution from trimming empty fields.
    config_values="$(env -u GKEYLL_CI_CLUSTER -u SLURM_CI_ENV_SCRIPT bash -e -c '
        source "$1" >&2
        printf "%s\n%s\n%s\n." "${GKEYLL_CI_CLUSTER:-}" "${SLURM_CI_ENV_SCRIPT+x}" "${SLURM_CI_ENV_SCRIPT:-}"
    ' bash "$config")"
    config_values="${config_values%$'\n.'}"
    cluster="${GKEYLL_CI_CLUSTER-${config_values%%$'\n'*}}"
    config_values="${config_values#*$'\n'}"
    [[ "$cluster" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || die "invalid Slurm profile ID: $cluster"
    profile="$SCRIPT_DIR/slurm-clusters/slurm_ci_profile_${cluster}.sh"
    [[ -f "$profile" ]] || die "Slurm profile not found: $profile"
    env_script="$(bash -c 'source "$1" >&2; printf "%s" "${SLURM_CI_ENV_SCRIPT:-}"' bash "$profile")"
    if [[ "${config_values%%$'\n'*}" == x ]]; then
        env_script="${config_values#*$'\n'}"
    fi
    env_script="${SLURM_CI_ENV_SCRIPT-$env_script}"
    [[ "$env_script" =~ ^[A-Za-z0-9_./-]+$ && "$env_script" != /* && "/$env_script/" != *'/../'* ]] || die 'invalid Slurm environment script path'
    env_script="$SCRIPT_DIR/../../$env_script"
    [[ -f "$env_script" ]] || die "Slurm environment script not found: $env_script"
    module_name="$(awk '$1 == "module" && $2 == "load" && $3 ~ /^(python[0-9]*|anaconda[0-9]*)\// {print $3}' "$env_script")"
    [[ "$module_name" != *$'\n'* ]] || die "multiple Python modules in $env_script"
    if [[ -n "$module_name" ]]; then
        type module >/dev/null 2>&1 || die 'module command is unavailable for Slurm setup'
        : "${PS1:=}"
        module load "$module_name" || die "could not load Python module: $module_name"
    fi
    command -v python3 >/dev/null 2>&1 || die 'Slurm setup requires Python 3.9 or newer'
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' || die 'Slurm setup requires Python 3.9 or newer'
}

list_slurm_profiles() {
    local profile_file profile_name
    echo "Configured Slurm profiles:"
    for profile_file in "$SCRIPT_DIR"/slurm-clusters/slurm_ci_profile_*.sh; do
        [[ -f "$profile_file" ]] || continue
        profile_name="${profile_file##*/}"
        profile_name="${profile_name#slurm_ci_profile_}"
        printf '  %s\n' "${profile_name%.sh}"
    done
}

usage() {
    cat <<'EOF'
Usage:
  gkeyll-ci.sh <platform> <command> [flags]
  gkeyll-ci.sh <command> -h
  gkeyll-ci.sh ok2fail (--pr NUMBER | --commit REF --baseline-ref REF) --ok2fail [FILE]

Platforms:
  personal       Local personal-computer Jenkins CI.
  slurm          Slurm cluster selected by GKEYLL_CI_CLUSTER.
  team           Local team-workstation Jenkins CI.

Commands:
  setup          Configure a fresh or helper-managed Jenkins controller.
  scan           Discover branches and report scheduled builds (team only).
  start          Start a Slurm Jenkins controller.
  validate       Validate a Slurm profile and show submission arguments.
  run            Queue a pull-request or candidate/baseline comparison build.
  active         List queued and running work.
  recent         List retained builds.
  info           Show detailed information for a retained build.
  artifact       List or download retained build artifacts.
  status         Show the state of a queued or known build.
  follow         Wait for and stream the console of a queued or known build.
  abort          Cancel a queued or running build.

Examples:
  gkeyll-ci.sh personal run --pr 1128 --follow
  export GKEYLL_CI_CLUSTER=stellar_cpu
  gkeyll-ci.sh slurm recent
  gkeyll-ci.sh slurm status --queue 42
  gkeyll-ci.sh slurm info --build 6
  GKEYLL_CI_CLUSTER=perlmutter_gpu gkeyll-ci.sh slurm validate
  gkeyll-ci.sh personal artifact --build 6 --fetch --only ci-regression-summary.txt
  gkeyll-ci.sh team scan

Use `gkeyll-ci.sh <command> -h` for flags shared by CI platforms, or
`gkeyll-ci.sh <platform> <command> -h` for platform-specific command help.
This wrapper forwards platform-qualified commands and environment variables
unchanged to the selected client.
EOF
    list_slurm_profiles
}

command_usage() {
    case "$1" in
        setup) cat <<'EOF'
Usage: gkeyll-ci.sh <platform> setup [--config FILE] [--dry-run | --check]

Configure a fresh or helper-managed controller from a protected Bash file.
--dry-run validates locally without applying changes.
--check inspects the configured installation without applying changes.
EOF
        ;;
        run) cat <<'EOF'
Usage: gkeyll-ci.sh run (--pr NUMBER | --candidate-ref REF --baseline-ref REF) [--allow-behind-candidate] [--follow]

Flags:
  --pr NUMBER           Build GitHub pull request NUMBER.
  --candidate-ref REF   Candidate branch or commit; requires --baseline-ref.
  --baseline-ref REF    Baseline branch or commit; requires --candidate-ref.
  --allow-behind-candidate  Permit a candidate that does not contain the baseline.
  --ok2fail [FILE]      Upload numerical/layout acknowledgments (bare flag uses the local default).
  --follow              Stream the build console after Jenkins queues it.

Specify a platform to run the build: gkeyll-ci.sh <platform> run ...
EOF
        ;;
        active) cat <<'EOF'
Usage: gkeyll-ci.sh active

This command takes no flags. Specify a platform: gkeyll-ci.sh <platform> active
EOF
        ;;
        recent) cat <<'EOF'
Usage: gkeyll-ci.sh recent [--limit NUMBER]

Flags:
  --limit NUMBER        Number of retained builds to list (default: 10).

Specify a platform to list builds: gkeyll-ci.sh <platform> recent ...
EOF
        ;;
        status) cat <<'EOF'
Usage: gkeyll-ci.sh status (--queue ID | --build NUMBER)

Flags:
  --queue ID            Inspect a Jenkins queue item.
  --build NUMBER        Inspect a known Jenkins build.

Specify a platform to inspect the build: gkeyll-ci.sh <platform> status ...
EOF
        ;;
        info) cat <<'EOF'
Usage: gkeyll-ci.sh info --build NUMBER

Flags:
  --build NUMBER        Show detailed information for a retained Jenkins build.

Specify a platform: gkeyll-ci.sh <platform> info --build NUMBER
EOF
        ;;
        artifact) cat <<'EOF'
Usage: gkeyll-ci.sh artifact --build NUMBER [--list | --fetch [--only PATH[,PATH...]] [--output-dir DIR]]

Flags:
  --build NUMBER        Select a retained Jenkins build.
  --list                List artifacts (the default).
  --fetch               Download artifacts.
  --only PATHS          Comma-separated artifact-relative paths to download.
  --output-dir DIR      New directory for downloaded artifacts.

Specify a platform: gkeyll-ci.sh <platform> artifact ...
EOF
        ;;
        follow) cat <<'EOF'
Usage: gkeyll-ci.sh follow (--queue ID | --build NUMBER)

Flags:
  --queue ID            Wait for this queue item, then stream its build.
  --build NUMBER        Stream this known Jenkins build.

Specify a platform to follow the build: gkeyll-ci.sh <platform> follow ...
EOF
        ;;
        abort) cat <<'EOF'
Usage: gkeyll-ci.sh abort (--queue ID | --build NUMBER)

Flags:
  --queue ID            Cancel this Jenkins queue item.
  --build NUMBER        Abort this running Jenkins build.

Specify a platform to cancel the build: gkeyll-ci.sh <platform> abort ...
EOF
        ;;
        validate) cat <<'EOF'
Usage: gkeyll-ci.sh slurm validate

Validate the reviewed profile selected by GKEYLL_CI_CLUSTER and display resolved settings and allocations.
This command does not contact Jenkins or submit Slurm jobs.
EOF
        ;;
        start) cat <<'EOF'
Usage: gkeyll-ci.sh start

This command takes no flags and is available on every configured Slurm profile.
Select a profile with GKEYLL_CI_CLUSTER, then run: gkeyll-ci.sh slurm start
EOF
        ;;
        scan) cat <<'EOF'
Usage: gkeyll-ci.sh scan

This command takes no flags and is available on team.
Specify a platform: gkeyll-ci.sh team scan
EOF
        ;;
    esac
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

main() {
    (($# > 0)) || { usage >&2; exit 2; }

    local platform="$1" client cluster
    if (($# == 3)) && [[ "$platform" == personal || "$platform" == slurm || "$platform" == team ]] && [[ "$2" == run && ( "$3" == -h || "$3" == --help ) ]]; then
        command_usage run | sed "s/gkeyll-ci.sh run/gkeyll-ci.sh $platform run/; /^Specify a platform/d"
        return
    fi
    case "$platform" in
        setup|scan|start|validate|run|active|recent|info|artifact|status|follow|abort)
            if (($# == 2)) && [[ "$2" == -h || "$2" == --help ]]; then
                command_usage "$platform"
                return
            fi
            usage >&2
            die "specify a platform before the $platform command"
            ;;
        -h|--help|help)
            (($# == 1)) || die 'usage: gkeyll-ci.sh <platform> <command> [flags]'
            usage
            return
            ;;
        personal) client='jenkins-personal.sh' ;;
        team) client='jenkins-team-workstation.sh' ;;
        slurm)
            shift
            if (($# == 1)) && [[ "$1" == -h || "$1" == --help || "$1" == help ]]; then
                usage
                return
            fi
            (($# > 0)) || die 'provide a command (try: gkeyll-ci.sh slurm --help)'
            cluster="${GKEYLL_CI_CLUSTER:-}"
            [[ -n "$cluster" ]] || {
                list_slurm_profiles >&2
                die 'set GKEYLL_CI_CLUSTER to a profile ID, e.g. export GKEYLL_CI_CLUSTER=stellar_cpu'
            }
            exec "$SCRIPT_DIR/jenkins-slurm_cluster.sh" "$cluster" "$@"
            ;;
        *) usage >&2; die "unknown CI platform: $platform (use slurm for Slurm clusters)" ;;
    esac
    shift

    (($# > 0)) || die "provide a command for the $platform CI client (try: gkeyll-ci.sh $platform --help)"
    exec "$SCRIPT_DIR/$client" "$@"
}

# Snapshot local inputs before setup/client re-exec. The helper owns temporary cleanup.
if [[ "${1:-}" == ok2fail ]]; then
    shift
    exec python3 "$SCRIPT_DIR/acknowledgments.py" publish "$@"
fi
if [[ "${2:-}" == run && -z "${GKEYLL_CI_OK2FAIL_UPLOAD:-}" ]]; then
    for argument in "$@"; do
        if [[ "$argument" == --ok2fail ]]; then
            exec python3 "$SCRIPT_DIR/acknowledgments.py" submit -- "$0" "$@"
        fi
    done
fi

# Resolve installation settings before platform dispatch (not PR-controlled).
if (( $# >= 2 )) && [[ "$1" == personal || "$1" == slurm || "$1" == team ]]; then
    if [[ "$2" == setup ]]; then
        platform="$1"
        shift 2
        for argument in "$@"; do
            if [[ "$argument" == -h || "$argument" == --help ]]; then
                command_usage setup
                exit 0
            fi
        done
        if [[ "$platform" == slurm ]]; then slurm_setup_python "$@"; fi
        exec python3 "$SCRIPT_DIR/jenkins_setup.py" "$platform" setup "$@"
    fi
    if [[ "${GKEYLL_CI_CLIENT_APPLIED:-}" != 1 ]]; then
        export GKEYLL_CI_CLIENT_APPLIED=1
        platform="$1"
        shift
        exec python3 "$SCRIPT_DIR/jenkins_setup.py" "$platform" client "$@"
    fi
fi

main "$@"
