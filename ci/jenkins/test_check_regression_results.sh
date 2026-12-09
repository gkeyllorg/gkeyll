#!/usr/bin/env bash
# Focused numerical and layout acknowledgment policy, using disposable result databases.
set -euo pipefail
gkeyll="${1:?Usage: $0 /path/to/gkeyll}"
readonly script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly work_dir="$(mktemp -d "${TMPDIR:-/tmp}/gkeyll-ci-ack-test.XXXXXX")"
trap 'rm -rf "$work_dir"' EXIT
results="$work_dir/results"
baseline="$work_dir/baseline"
mkdir -p "$results/moments" "$baseline/moments"
for tree in "$results" "$baseline"; do
  sqlite3 "$tree/moments/regressiondb" <<'SQL'
CREATE TABLE RegressionMeta (guid TEXT, run_mode TEXT);
INSERT INTO RegressionMeta VALUES ('fixture', 'check');
CREATE TABLE RegressionData (guid TEXT, name TEXT, status INTEGER, runlog TEXT);
SQL
done
sqlite3 "$baseline/moments/regressiondb" "INSERT INTO RegressionData VALUES ('fixture','moments/creg/rt_test',-2,'');"
run_case() {
  local name="$1" status="$2" kind="$3" input="$4" expected="$5" acked="$6" candidate_only="$7"
  sqlite3 "$results/moments/regressiondb" "DELETE FROM RegressionData; INSERT INTO RegressionData VALUES ('fixture','moments/creg/$name',$status,char(10)||'GKEYLL_COMPARISON_V1=$kind'||char(10));"
  printf '%s\n' "$input" > "$work_dir/input.txt"
  local result=0
  "$gkeyll" -S "$script_dir/check_regression_results.lua" "$results" "$work_dir/input.txt" "$work_dir/summary.txt" "$baseline" > "$work_dir/log" 2>&1 || result=$?
  if [[ "$result" != "$expected" ]]; then cat "$work_dir/log"; exit 1; fi
  grep -Fx "c_regression_acknowledged=$acked" "$work_dir/summary.txt"
  grep -Fx "c_regression_candidate_only=$candidate_only" "$work_dir/summary.txt"
}
run_case rt_test 0 numerical '' 1 0 0
run_case rt_test 0 numerical 'moments/rt_test # expected' 0 1 0
run_case rt_test 0 numerical 'rt_test # expected' 0 1 0
run_case rt_test 0 layout '' 1 0 0
run_case rt_test 0 layout 'moments/creg/rt_test' 0 1 0
run_case rt_test 0 layout 'rt_test # changed grid' 0 1 0
run_case rt_test 0 numerical 'rt_test' 0 1 0
run_case rt_test 0 invalid 'rt_test' 1 0 0
run_case rt_test 0 unknown 'rt_test' 1 0 0
run_case rt_test 0 no_baseline 'rt_test' 1 0 0
for status in -3 -4 -5 -6; do
  for kind in numerical layout; do run_case rt_test "$status" "$kind" 'rt_test' 1 0 0; done
done
run_case rt_new 0 no_baseline '' 0 0 1
run_case rt_new 0 invalid 'rt_new' 1 0 0
run_case rt_test 1 pass 'rt_test' 0 0 0
echo 'Numerical and layout acknowledgment tests passed'
