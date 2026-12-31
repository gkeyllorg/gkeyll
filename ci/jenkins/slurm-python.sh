#!/usr/bin/env bash
# Source in each Jenkins shell that needs Python before site modules are loaded.
gkeyll_ci_python_root="${1:?trusted source root required}"
gkeyll_ci_python_script="${2:?machine environment script required}"
[[ "$gkeyll_ci_python_script" =~ ^[A-Za-z0-9_./-]+$ && "$gkeyll_ci_python_script" != /* && "/$gkeyll_ci_python_script/" != *'/../'* ]] || {
    echo 'ERROR: invalid Slurm machine environment script path' >&2; return 2
}
gkeyll_ci_python_file="$gkeyll_ci_python_root/$gkeyll_ci_python_script"
[[ -f "$gkeyll_ci_python_file" ]] || { echo "ERROR: missing machine environment script: $gkeyll_ci_python_file" >&2; return 2; }
gkeyll_ci_python_module="$(awk '$1 == "module" && $2 == "load" && $3 ~ /^(python[0-9]*|anaconda[0-9]*)\/[^[:space:]]+$/ {print $3}' "$gkeyll_ci_python_file")"
[[ "$gkeyll_ci_python_module" != *$'\n'* ]] || { echo "ERROR: multiple Python modules in $gkeyll_ci_python_file" >&2; return 2; }
if [[ -n "$gkeyll_ci_python_module" ]]; then
    type module >/dev/null 2>&1 || { echo 'ERROR: module command unavailable' >&2; return 2; }
    : "${PS1:=}"
    module load "$gkeyll_ci_python_module" || { echo "ERROR: cannot load $gkeyll_ci_python_module" >&2; return 2; }
fi
command -v python3 >/dev/null 2>&1 && python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' || {
    echo 'ERROR: Slurm Jenkins requires Python 3.9 or newer; check the Python module in the machine environment script' >&2
    return 2
}
printf 'Slurm Jenkins Python: %s (%s)\n' "$(command -v python3)" "$(python3 --version 2>&1)" >&2
unset gkeyll_ci_python_root gkeyll_ci_python_script gkeyll_ci_python_file gkeyll_ci_python_module
