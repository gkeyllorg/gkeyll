#!/usr/bin/env python3
"""Build CI Markdown artifacts and publish build-specific GitHub Check runs.

Only run authenticated commands from trusted CI code. GITHUB_TOKEN is a
short-lived App installation token, bound separately for each API operation.
"""

import argparse
import contextlib
import math
import platform
import shutil
import sqlite3
import subprocess
import datetime
import email.utils
import json
import os
import re
import selectors
import shlex
import time
import tempfile
import socket
from pathlib import Path
import sys
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.github.com"
DEFAULT_REPO = "gkeyllorg/gkeyll"
DETAIL_LIMIT = 6000


# ---- helpers ---------------------------------------------------------------

def read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def read_kv(path):
    """Parse key=value lines. Repeated keys accumulate into a list."""
    values = {}
    for line in read_text(path).splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        values.setdefault(key, []).append(value)
    return values


def first(values, key, default=""):
    return values.get(key, [default])[0] if values.get(key) else default


def short(sha):
    return sha[:7] if re.fullmatch(r"[0-9a-fA-F]{40}", sha or "") else (sha or "?")


def describe(selector, commit):
    """'main @ `abc1234`', or just the short SHA when the selector is a SHA,
    or 'main (not reached)' when the run ended before that tree was built."""
    if not commit:
        return "{} (not reached)".format(selector)
    if re.fullmatch(r"[0-9a-fA-F]{40}", selector or ""):
        return code(short(commit))
    return "{} @ {}".format(selector, code(short(commit)))


def code(text):
    return "`" + text.replace("`", "'") + "`"


def truncate(text, limit):
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... [truncated {} characters]".format(len(text) - limit)


def fenced(text, lang="text"):
    return "```{}\n{}\n```".format(lang, text.rstrip("\n").replace("```", "'''"))


# ---- build -----------------------------------------------------------------

STATE_LABEL = {
    "success": ":white_check_mark: passed",
    "failure": ":x: failed",
    "error": ":warning: errored or aborted",
    "pending": ":hourglass: running",
}


def regression_section(title, summary_file):
    values = read_kv(summary_file)
    if not values:
        return ""
    passed = first(values, "c_regression_passed", "?")
    candidate_only = first(values, "c_regression_candidate_only", "0")
    acked = first(values, "c_regression_acknowledged", "0")
    unacked = first(values, "c_regression_unacknowledged", "0")
    lines = ["**{}:** {} passed, {} candidate-only, {} acknowledged, {} unacknowledged".format(
        title, passed, candidate_only, acked, unacked)]
    layers = [entry.split(":") for entry in values.get("c_regression_layer", [])]
    layers = [row for row in layers if len(row) == 4]
    if layers:
        lines += ["", "| Layer | Passed | Acknowledged | Failed |", "| --- | ---: | ---: | ---: |"]
        for layer, p, a, f in layers:
            mark = " :x:" if f != "0" else ""
            lines.append("| {} | {} | {} | {}{} |".format(layer, p, a, f, mark))
    failures = values.get("c_regression_failure", [])
    if failures:
        details = {}
        for entry in values.get("c_regression_failure_detail", []):
            name, _, line = entry.partition("|")
            details.setdefault(name, []).append(line)
        lines += ["", "| Failing test | Status |", "| --- | --- |"]
        for entry in failures:
            name, _, status = entry.rpartition(":")
            lines.append("| {} | {} |".format(code(name or entry), status or "fail"))
        for entry in failures:
            name = entry.rpartition(":")[0] or entry
            if details.get(name):
                lines += ["", "<details><summary>{}: files that differ from the baseline</summary>".format(code(name)),
                          "", fenced("\n".join(details[name])), "", "</details>"]
    acked_tests = values.get("c_regression_acknowledged_test", [])
    if acked_tests:
        lines += ["", "Acknowledged diffs (new or updated versus the baseline): "
                  + ", ".join(code(t) for t in acked_tests)]
    candidate_only_tests = values.get("c_regression_candidate_only_test", [])
    if candidate_only_tests:
        lines += ["", "Candidate-only tests (executed but not compared to a baseline): "
                  + ", ".join(code(t) for t in candidate_only_tests)]
    return "\n".join(lines)


ERROR_LINE = re.compile(
    r"\[ FAILED \]|\.\.\. failed$|^FAILED:|^Failed tests:|^FAIL |error:|undefined reference"
    r"|^make(\[\d+\])?: \*\*\*|[Ss]egmentation fault|Abort trap|Bus error|[Tt]imed? ?out")


def extract_errors(log_path, max_lines=40, tail_lines=15):
    """Pull the informative lines out of a build/test log: matches of ERROR_LINE
    plus the indented lines that follow a 'Failed tests:' summary."""
    lines = read_text(log_path).splitlines()
    picked, in_failed_block = [], False
    for number, line in enumerate(lines, 1):
        if in_failed_block and line.startswith("  "):
            picked.append("{}: {}".format(number, line))
            continue
        in_failed_block = line.startswith("Failed tests:")
        if ERROR_LINE.search(line):
            picked.append("{}: {}".format(number, line))
        if len(picked) >= max_lines:
            picked.append("... [more matches omitted]")
            break
    out = ["--- error lines ---"] + (picked or ["(no recognised error lines)"])
    out += ["--- last {} lines ---".format(tail_lines)] + lines[-tail_lines:]
    return "\n".join(out)


LAYER_ORDER = ["core", "moments", "vlasov", "gyrokinetic", "pkpm"]


def unit_results(results_file):
    """Parse 'PASS <layer>: <test>' / 'FAIL <layer>: <test>' lines into
    {layer: {"passed": n, "failed": [test, ...]}}, or None if absent."""
    text = read_text(results_file)
    if not text:
        return None
    layers = {}
    for line in text.splitlines():
        match = re.match(r"^(PASS|FAIL) (\S+): (\S+)", line)
        if not match:
            continue
        entry = layers.setdefault(match.group(2), {"passed": 0, "failed": []})
        if match.group(1) == "PASS":
            entry["passed"] += 1
        else:
            entry["failed"].append(match.group(3))
    return layers


def assertion_lines(test, log_file, limit=8):
    """Lines the unit-test framework printed for a failing test: the
    '[ FAILED ]' check names and 'file.c:NN: Check ... failed' lines."""
    picked, want = [], test + ".c:"
    lines = read_text(log_file).splitlines()
    for index, line in enumerate(lines):
        if want in line:
            if index and "[ FAILED ]" in lines[index - 1] and (not picked or picked[-1] != lines[index - 1].strip()):
                picked.append(lines[index - 1].strip())
            picked.append(line.strip())
        if len(picked) >= limit:
            picked.append("...")
            break
    return picked


def unit_section(label, results_file, log_file):
    layers = unit_results(results_file)
    if layers is None:
        return "", 0, []
    order = LAYER_ORDER + sorted(set(layers) - set(LAYER_ORDER))
    rows, nfail, failing = [], 0, []
    for layer in order:
        if layer not in layers:
            continue
        entry = layers[layer]
        failed = entry["failed"]
        nfail += len(failed)
        failing += ["{}: {}".format(layer, t) for t in failed]
        mark = " :x:" if failed else ""
        rows.append("| {} | {} | {}{} | {} |".format(
            layer, entry["passed"], len(failed), mark, ", ".join(code(t) for t in failed)))
    total = sum(e["passed"] for e in layers.values())
    head = "{} unit tests: {} passed, {} failed".format(label, total, nfail)
    table = ["| Layer | Passed | Failed | Failing tests |", "| --- | ---: | ---: | --- |"] + rows
    if nfail:
        body = ["**{}**".format(head), ""] + table
    else:  # all green: keep the per-layer table one click away; no markup in <summary>
        body = ["<details><summary>{}</summary>".format(head), ""] + table + ["", "</details>"]
    for layer in order:
        for test in layers.get(layer, {}).get("failed", []):
            detail = assertion_lines(test, log_file)
            if detail:
                body += ["", "<details><summary>{}: failed checks</summary>".format(code(test)),
                         "", fenced("\n".join(detail)), "", "</details>"]
    return "\n".join(body), nfail, failing


def status_description(result, stage, unit_fail, unit_failing, regression_files):
    """One line for the GitHub status: name what failed, or what passed."""
    adas = [read_kv('ci-' + label + '-adas-cache.txt') for label in ('candidate', 'baseline')]
    if any(first(item, 'status') == 'unavailable' and first(item, 'used_cache') != 'true' for item in adas):
        return 'OpenADAS unavailable; ADAS download failed.'
    if result == 'success' and any(first(item, 'status') == 'unavailable' for item in adas):
        return 'Passed using cached ADAS data; OpenADAS unavailable.'
    if result == "success":
        count = sum(int(first(read_kv(path), 'c_regression_acknowledged', '0')) for path in regression_files)
        return ("Passed with {} acknowledged difference(s).".format(count) if count
                else "Passed: unit tests and C regressions.")
    if result == "error":
        return "Aborted or errored at stage: {}.".format(stage)
    if unit_fail:
        by_layer = {}
        for item in unit_failing:
            by_layer[item.split(":")[0]] = by_layer.get(item.split(":")[0], 0) + 1
        return "Failed: unit tests ({}).".format(
            ", ".join("{} {}".format(l, n) for l, n in by_layer.items()))
    failing = []
    for path in regression_files:
        failing += [e.rpartition(":")[0] for e in read_kv(path).get("c_regression_failure", [])]
    if failing:
        by_layer = {}
        for name in failing:
            by_layer[name.split("/")[0]] = by_layer.get(name.split("/")[0], 0) + 1
        return "Failed: C regressions ({}).".format(
            ", ".join("{} {}".format(l, n) for l, n in by_layer.items()))
    return "Failed at stage: {}.".format(stage)


def failure_detail():
    detail = read_text("ci-failure-detail.txt").strip()
    if detail:
        # The pipeline records which log the failed command wrote; re-scan it
        # here so the extraction heuristics live in one testable place.
        match = re.search(r"^Full log: (\S+)", detail, re.M)
        command = re.search(r"^Command: (.*)$", detail, re.M)
        if match and os.path.isfile(match.group(1)):
            head = ["Command: " + command.group(1)] if command else []
            head.append("Full log: {} (archived with the build)".format(match.group(1)))
            return "\n".join(head) + "\n" + extract_errors(match.group(1))
        return detail
    # HPC pipelines: fall back to the most recent Slurm output, if any.
    outs = [p for p in os.listdir(".") if p.startswith("slurm-") and p.endswith(".out")]
    if not outs:
        return ""
    newest = max(outs, key=lambda p: os.path.getmtime(p))
    tail = read_text(newest).splitlines()[-40:]
    return "{} (last 40 lines)\n{}".format(newest, "\n".join(tail))


def timing_section():
    values = read_kv("ci-timing-summary.txt")
    rows = [(k, first(values, k)) for k in values if k.endswith("_seconds")]
    rows = [(k, v) for k, v in rows if v and v != "not-recorded"]
    if not rows:
        return ""
    body = ["| Step | Seconds |", "| --- | ---: |"]
    body += ["| {} | {} |".format(k[:-len("_seconds")].replace("_", " "), v) for k, v in rows]
    return "<details><summary>Timings</summary>\n\n" + "\n".join(body) + "\n\n</details>"


def artifact_command(platform, build_number):
  """Use public CLI modes; cluster report names select a Slurm profile."""
  command = "./ci/jenkins/gkeyll-ci.sh"
  if platform in ("personal", "team"):
    command += " " + platform
  else:
    command = "GKEYLL_CI_CLUSTER={} {} slurm".format(shlex.quote(platform), command)
  return "{} artifact --build {} --fetch".format(command, shlex.quote(str(build_number)))


def acknowledgment_section(summary_paths):
  path = Path('ci-ok2fail.json')
  if not path.exists():
    return ''
  value = json.loads(path.read_text(encoding='utf-8'))
  lines = ['**Acknowledgments:** ' + code(value['source'])]
  if value.get('comment_url'):
    lines.append('Selected [GitHub comment]({}) by {}.'.format(value['comment_url'], code(value['author'])))
  lines += ['**Warning:** ' + warning for warning in value.get('warnings', [])]
  observed, acknowledged, details = {}, set(), {}
  for path in summary_paths:
    data = read_kv(path)
    acknowledged.update(data.get('c_regression_acknowledged_test', []))
    for row in data.get('c_regression_acknowledged_detail', []):
      name, detail = row.split('|', 1)
      details.setdefault(name, []).append(detail)
    for row in data.get('c_regression_observed', []):
      name, status, kind = row.split('|', 2)
      observed.setdefault(name, []).append((status, kind))
  if value['entries']:
    lines += ['', '| Test | Reason | Outcome |', '| --- | --- | --- |']
  for entry in value['entries']:
    name = entry['test']
    matches = [test for test in observed if name in (test, test.split('/')[0] + '/' + test.split('/')[-1], test.split('/')[-1])]
    if len(matches) > 1:
      outcome = 'Ambiguous name; not acknowledged'
    elif not matches:
      outcome = 'No executed test matched'
    else:
      test = matches[0]
      results = observed[test]
      states = []
      if test in acknowledged:
        if any(status == 'fail' and kind == 'layout' for status, kind in results):
          states.append('Output layout changes acknowledged')
        if any(status == 'fail' and kind == 'numerical' for status, kind in results):
          states.append('Numerical differences acknowledged')
      if any(status == 'pass' for status, kind in results):
        states.append('Passed')
      if any(status in ('skip', 'create') for status, kind in results):
        states.append('Not executed for comparison')
      if any(status == 'fail' and kind not in ('numerical', 'layout', 'no_baseline') or status in ('crash', 'timeout', 'compile_fail', 'no_output') for status, kind in results):
        states.append('Failure cannot be acknowledged')
      outcome = '; '.join(states) or 'See regression results'
    escape = lambda text: str(text).replace('|', '&#124;').replace('\n', ' ').replace('<', '&lt;').replace('>', '&gt;')
    lines.append('| {} | {} | {} |'.format(code(name), escape(entry['reason'] or 'Unspecified'), outcome))
  for name, rows in sorted(details.items()):
    lines += ['', '<details><summary>{}: acknowledged differences</summary>'.format(code(name)),
              '', fenced('\n'.join(dict.fromkeys(rows))), '', '</details>']
  lines.append('Exact input, effective list, and revision provenance are archived as `ci-ok2fail*` artifacts.')
  return '\n'.join(lines)


def build_report(args):
    selection = read_kv("ci-selection.txt")
    preflight = read_kv("ci-baseline-preflight.txt")
    cache = read_kv("ci-baseline-cache.txt")
    dependency_cache = read_kv("ci-candidate-dependency-cache.txt")
    adas_cache = (next((item for item in
                       (read_kv("ci-candidate-adas-cache.txt"), read_kv("ci-baseline-adas-cache.txt"))
                       if first(item, "status") == "unavailable"), None)
                  or read_kv("ci-candidate-adas-cache.txt") or read_kv("ci-baseline-adas-cache.txt"))
    candidate = read_text("ci-candidate-commit.txt").strip() or first(preflight, "candidate_commit")
    baseline = read_text("ci-baseline-commit.txt").strip() or first(preflight, "baseline_commit")
    failure = read_kv("ci-failure-summary.txt")
    build_number = os.environ.get("BUILD_NUMBER", "?")
    node = os.environ.get("NODE_NAME", "")
    if node in ("", "built-in", "master"):
        node = os.environ.get("HOSTNAME") or socket.gethostname().split(".")[0]

    parts = []
    parts.append("### Gkeyll CI on {}: {}".format(
        code(args.platform), STATE_LABEL.get(args.result, args.result)))

    candidate_sel = first(selection, "candidate_selector", "PR #{}".format(args.pr) if args.pr else "?")
    baseline_sel = first(selection, "baseline_selector", "?")
    meta = ["**Candidate:** " + describe(candidate_sel, candidate),
            "**Baseline:** " + describe(baseline_sel, baseline)]
    # No controller URL: every controller is loopback-only, so a link would be
    # dead for everyone but the machine owner. The build number is what that
    # owner needs to fetch artifacts (see the footer).
    finished = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta.append("**Run:** {} build #{} on {}, finished {}".format(
        code(args.platform), build_number, code(node), finished))
    meta.append("**Reporting:** " + ("GitHub Checks enabled" if args.github_reporting else "local artifacts only"))
    if preflight:
        behind = first(preflight, "behind_by", "?")
        override = first(preflight, "override", "false")
        state = "override enabled" if override == "true" else "verified"
        meta.append("**Baseline preflight:** {} ({} commit(s) behind)".format(state, behind))
    if cache:
        meta.append("**Baseline cache:** {} ({})".format(
            first(cache, "status", "unknown"), code(short(first(cache, "baseline_commit", baseline)))))
    if dependency_cache:
        meta.append("**Dependencies:** {}".format(first(dependency_cache, "status", "unknown")))
    if adas_cache:
        state = first(adas_cache, "status", "unknown")
        meta.append("**OpenADAS:** {}".format(
            ("unavailable; using cached data" if first(adas_cache, "used_cache") == "true"
             else "unavailable; download failed") if state == "unavailable" else "data cache " + state))
    parts.append("  \n".join(meta))

    stage = first(failure, "stage", "unknown")
    if args.result != "success":
        message = re.sub(r"^(?:[A-Za-z_$][\w$]*\.)+[A-Z]\w*(?:Exception|Error): ", "", first(failure, "message", ""))
        parts.append("**Failed at stage:** {}{}".format(stage, " — " + message if message else ""))

    unit_fail, unit_failing = 0, []
    for label, results_file, log_file in (("Candidate", "candidate-unit-results.txt", "candidate-unit-test.log"),
                                          ("Baseline", "baseline-unit-results.txt", "baseline-unit-test.log")):
        section, nfail, failing = unit_section(label, results_file, log_file)
        if section:
            parts.append(section)
            unit_fail += nfail
            unit_failing += failing

    if args.result != "success":
        detail = failure_detail()
        # With a structured unit-test table above, the raw log excerpt is only
        # needed when the failure was something else (compile error, crash...).
        if detail and not unit_fail:
            parts.append("<details><summary>Failure detail</summary>\n\n"
                         + fenced(truncate(detail, DETAIL_LIMIT)) + "\n\n</details>")

    # Personal/team and retained older runs still use the original serial name.
    serial_summary = ("ci-serial-regression-summary.txt" if os.path.isfile("ci-serial-regression-summary.txt")
                      else "ci-regression-summary.txt")
    regression_summaries = [("Serial C regressions", serial_summary),
                            ("Parallel C regressions", "ci-parallel-regression-summary.txt")]
    for title, path in regression_summaries:
        section = regression_section(title, path)
        if section:
            parts.append(section)

    acknowledgment = acknowledgment_section([path for _, path in regression_summaries])
    if acknowledgment:
        parts.append(acknowledgment)

    try:
        parts.append(observation_sections())
    except Exception as error:
        parts.append("**Warning:** advisory observations unavailable: " + code(str(error)))

    timings = timing_section()
    if timings:
        parts.append(timings)

    parts.append("_Logs and regression databases stay on that machine; its owner can fetch them with "
                 "`{}`._".format(artifact_command(args.platform, build_number)))

    report = "\n\n".join(parts) + "\n"
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(report)
    print("Wrote {} ({} characters)".format(args.output, len(report)))
    line = status_description(args.result, stage, unit_fail, unit_failing,
                              [path for _, path in regression_summaries])
    with open("ci-status-description.txt", "w", encoding="utf-8") as f:
        f.write(line + "\n")
    print("Status description: " + line)


# ---- publish ---------------------------------------------------------------

def api(method, url, token=None, payload=None, cache=None):
  data = json.dumps(payload).encode() if payload is not None else None
  headers = {
    "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
    "Content-Type": "application/json", "User-Agent": "gkeyll-ci-report"}
  if token:
    headers["Authorization"] = "Bearer " + token
  if cache and method == 'GET' and cache.get('etag'):
    headers['If-None-Match'] = cache['etag']
  request = urllib.request.Request(url, data=data, method=method, headers=headers)
  # POST creation is recovered by external_id on the next publication attempt.
  attempts = 1 if method == "POST" else 3
  waited = 0
  for attempt in range(attempts):
    try:
      with urllib.request.urlopen(request, timeout=45) as response:
        body = response.read().decode("utf-8", "replace")
        try:
          value = json.loads(body) if body else None
          if cache is not None and method == 'GET':
            cache.update(etag=response.headers.get('ETag', ''), value=value,
                         remaining=response.headers.get('X-RateLimit-Remaining'))
          return value, response.headers.get("Link", "")
        except ValueError:
          raise RuntimeError("GitHub API returned invalid JSON") from None
    except urllib.error.HTTPError as err:
      if err.code == 304 and cache is not None and 'value' in cache:
        cache['remaining'] = err.headers.get('X-RateLimit-Remaining')
        err.close()
        return cache['value'], ''
      primary_exhausted = err.headers.get("X-RateLimit-Remaining") == "0"
      limited = err.code == 429 or (err.code == 403 and (
        err.headers.get("Retry-After") or primary_exhausted))
      retry = limited or err.code in (500, 502, 503, 504)
      delay = 2
      retry_after = err.headers.get("Retry-After")
      reset = err.headers.get("X-RateLimit-Reset")
      deadline = "at least 60 seconds"
      try:
        if retry_after:
          delay = int(retry_after) if retry_after.isdigit() else max(0, email.utils.parsedate_to_datetime(retry_after).timestamp() - time.time())
          deadline = "Retry-After " + retry_after
        # The hourly reset is irrelevant to a secondary limit while primary
        # quota remains. If both limits apply, honor the later deadline.
        if limited and primary_exhausted and reset and reset.isdigit():
          reset_delay = max(2, int(reset) - time.time() + 1)
          if not retry_after or reset_delay > delay:
            delay = reset_delay
            deadline = "reset epoch " + reset
        elif limited and not retry_after:
          delay = 60  # GitHub's fallback exceeds our bounded retry budget.
      except (ValueError, TypeError, OverflowError):
        delay = 60  # Do not ignore an unrecognised retry deadline.
        deadline = "a valid retry deadline (unrecognised Retry-After header)"
      err.close()
      if retry and attempt + 1 < attempts and waited + delay <= 30:
        time.sleep(delay)
        waited += delay
        continue
      if limited:
        raise RuntimeError("GitHub API rate limit reached; retry after {}. CI requires this lookup; anonymous requests share the host's public-IP limit.".format(deadline)) from None
      raise RuntimeError("GitHub API {} failed: HTTP {} (check App installation, permissions, and rate limits)".format(method, err.code)) from None
    except (urllib.error.URLError, TimeoutError, socket.timeout):
      if attempt + 1 == attempts:
        raise RuntimeError("GitHub API {} unavailable".format(method)) from None
      time.sleep(2)


def repository_read(args):
  # Authentication is explicit: local runs must ignore ambient GITHUB_TOKEN.
  token = os.environ.get("GITHUB_TOKEN") if args.authenticated else None
  if args.authenticated and not token:
    raise RuntimeError("GITHUB_TOKEN is not set")
  root = "{}/repos/{}".format(API, DEFAULT_REPO)
  if args.command == "pr-base":
    if not re.fullmatch(r"[1-9][0-9]*", args.pr):
      raise RuntimeError("--pr must be a positive integer")
    result, _ = api("GET", root + "/pulls/" + args.pr, token)
    base = result.get("base") if isinstance(result, dict) else None
    value = base.get("ref") if isinstance(base, dict) else None
    if not isinstance(value, str) or not value or any(c.isspace() or ord(c) < 32 for c in value):
      raise RuntimeError("GitHub PR response has no valid base branch")
  else:
    if not all(re.fullmatch(r"[0-9a-fA-F]{40}", sha) for sha in (args.baseline, args.candidate)):
      raise RuntimeError("--baseline and --candidate must be full 40-character SHAs")
    result, _ = api("GET", root + "/compare/" + args.baseline + "..." + args.candidate, token)
    value = result.get("behind_by") if isinstance(result, dict) else None
    if type(value) is not int or value < 0:
      raise RuntimeError("GitHub comparison response has no valid behind_by count")
  print(value)


def next_link(link_header):
    for part in link_header.split(","):
        match = re.search(r'<([^>]+)>;\s*rel="next"', part)
        if match:
            return match.group(1)
    return None


def _publish_report(args):
  token = os.environ.get("GITHUB_TOKEN")
  if not token:
    raise RuntimeError("GITHUB_TOKEN is not set")
  if not re.fullmatch(r"[0-9a-fA-F]{40}", args.commit):
    raise RuntimeError("--commit must be a full 40-character SHA")
  runner = os.environ.get("GKEYLL_CI_RUNNER_ID", "")
  if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", runner):
    raise RuntimeError("GKEYLL_CI_RUNNER_ID is required")
  build_url = os.environ.get("BUILD_URL", "")
  if not build_url:
    raise RuntimeError("BUILD_URL is required for Check run identity")
  name = "Gkeyll / {} / {}".format(args.platform, runner)
  installation = os.environ.get("GKEYLL_CI_INSTALLATION_ID", "")
  if not re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", installation):
    raise RuntimeError("GKEYLL_CI_INSTALLATION_ID is required; rerun managed setup")
  external = installation + "#" + build_url + "#" + runner
  root = "{}/repos/{}/check-runs".format(API, args.repo)
  state_file = Path("ci-check-run.json")
  saved = {}
  try:
    candidate = json.loads(state_file.read_text())
    if isinstance(candidate, dict) and type(candidate.get("id")) is int and candidate["id"] > 0:
      saved = candidate
  except (OSError, ValueError):
    # This is only a lookup cache. Interrupted or unreadable state must not
    # prevent recovery using the validated installation/build identity.
    pass
  check_id = saved.get("id") if saved.get("external_id") == external and saved.get("commit") == args.commit else None
  if check_id:
    existing, _ = api("GET", root + "/" + str(int(check_id)), token)
    if existing.get("external_id") != external or existing.get("head_sha") != args.commit or existing.get("name") != name:
      raise RuntimeError("Stored Check run identity does not match this build")
  if not check_id:
    url = "{}/repos/{}/commits/{}/check-runs?per_page=100&filter=all".format(API, args.repo, args.commit)
    pages = 0
    while url:
      pages += 1
      if pages > 100:
        raise RuntimeError("Check run lookup exceeded pagination limit")
      result, link = api("GET", url, token)
      matches = [c for c in result.get("check_runs", []) if c.get("external_id") == external and c.get("name") == name]
      if matches:
        check_id = matches[0]["id"]
        break
      url = next_link(link)
  payload = {"name": name, "external_id": external, "details_url": build_url}
  if args.command == "start":
    # A repeated start must never reopen an already completed run.
    if check_id:
      return
    payload.update(head_sha=args.commit, status="in_progress")
  else:
    report = read_text(args.report)
    payload.update(status="completed", conclusion=args.result,
      output={"title": name, "summary": report[:65000] + ("\n\nFull report: Jenkins ci-report.md artifact (truncated here)." if len(report) > 65000 else "")})
    if not check_id:
      payload["head_sha"] = args.commit
  result, _ = api("PATCH" if check_id else "POST", root + ("/" + str(check_id) if check_id else ""), token, payload)
  descriptor, temporary = tempfile.mkstemp(dir=state_file.parent, prefix=".ci-check-run-")
  try:
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
      json.dump({"id": result["id"], "external_id": external, "commit": args.commit}, stream)
      stream.write("\n")
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(temporary, state_file)
  finally:
    if os.path.exists(temporary):
      os.unlink(temporary)
  print("GitHub Check: " + result.get("html_url", str(result["id"])))



def publish_report(args):
  # A lost POST response may still have created the Check. Retry through lookup,
  # never by blindly repeating creation. Final publication can recover start too.
  for attempt in range(3):
    try:
      return _publish_report(args)
    except RuntimeError as err:
      transient = "unavailable" in str(err) or re.search(r"HTTP (429|50[0234])", str(err))
      if not transient or attempt == 2:
        raise
      time.sleep(2)


# ---- Saved build/test observations -----------------------------------------
# Reporting is advisory. The command wrapper returns the command's exit status,
# even when collection fails. Never bind publishing credentials around it.
OBSERVATION_VERSION = 1
OBSERVATION_STEPS = ('unit-build', 'unit-test', 'regression-build', 'install',
                     'serial-compile', 'parallel-compile', 'serial-regression', 'parallel-regression')
ANSI_ESCAPE = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
COMPILER_WARNING = re.compile(r'^\s*"?(.+?)"?(?::\d+(?::\d+)?|\(\d+(?:,\s*\d+)?\)|,\s*line\s+\d+)\s*:\s*warning\b', re.I)
WARNING = re.compile(r'\bwarning\b(?:\s*#?\d+)?\s*[:\[]|\bWARNING\b', re.I)


def observation_write(path, value):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix='.ci-observations-')
  try:
    with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
      json.dump(value, stream, ensure_ascii=True, sort_keys=True)
      stream.write('\n')
    os.replace(temporary, path)
  finally:
    if os.path.exists(temporary):
      os.unlink(temporary)


def observation_probe(command, cwd=None, input_text=None):
  try:
    result = subprocess.run(command, cwd=cwd, input=input_text, capture_output=True, text=True, errors='replace', timeout=15)
    return result.stdout.strip() if result.returncode == 0 else ''
  except (OSError, subprocess.SubprocessError):
    return ''


def observation_normalize(text, root):
  text = ANSI_ESCAPE.sub('', text).replace(str(root / 'gkeyll') + '/', '').replace(str(root) + '/', '<tree>/')
  text = re.sub(r'(?<!\w)/[^\s:]*?/(?:baseline-cache/[^/]+/[0-9a-f]{40}|candidate-cache/[^/]+/[^/]+/[0-9a-f]{40})/gkeyll/', '', text)
  text = re.sub(r'(?<!\w)(?:\.\./|\./)+', '', text)
  return text


def observation_make_variables(source, names, makefile='Makefile', overrides=()):
  # Ask make to expand variables on a dedicated, prerequisite-free target. A
  # dry run of unit-run itself can execute its recursive $(MAKE) recipe.
  target = '__gkeyll_ci_observation__'
  recipe = '.PHONY: ' + target + '\n' + target + ': ; @' + ''.join(
    '$(info GKEYLL_CI_VAR:' + name + '=$(' + name + '))' for name in names) + ':'
  output = observation_probe(['make', '-n', '-f', makefile, '-f', '-', *overrides, target], source, recipe + '\n')
  return dict(re.findall(r'^GKEYLL_CI_VAR:([A-Z_]+)=(.*)$', output, re.M))


def observation_context(root, workers, mpi='', step=''):
  source = root / 'gkeyll'
  config = dict(re.findall(r'^([A-Z][A-Z0-9_]*)\s*[:?+]?=\s*(.*)$', read_text(source / 'config.mak'), re.M))
  flags = {key: observation_normalize(value, root) for key, value in config.items()
           if key in ('CC', 'CFLAGS', 'CXXFLAGS', 'NVCC', 'NVCCFLAGS', 'ARCH_FLAGS', 'CUDA_ARCH',
                      'USE_GPU', 'USE_MPI', 'USE_STRICT_FP', 'USE_DETERMINISTIC_REDUCTIONS_GPU', 'BUILD_APP')}
  effective = observation_make_variables(source,
    ('CC', 'CFLAGS', 'ARCH_FLAGS', 'CUDA_ARCH', 'NVCC_FLAGS', 'NVCC_MOM_FLAGS',
     'NVCC_FLUX_FLAGS', 'NVCC_BINOP_FLAGS', 'NVCC_RAD_FLAGS', 'LDFLAGS'),
    overrides=('GIT_TIP=<revision>', 'BUILD_DATE_STR=<build-date>'))
  flags.update({key: observation_normalize(value, root) for key, value in effective.items()})
  flags_complete = bool(effective)
  if step in ('serial-compile', 'parallel-compile', 'serial-regression', 'parallel-regression'):
    # runregression compiles with the installed external-input Makefile, whose
    # flags can differ from the library/unit-test build.
    regression = observation_make_variables(source, ('CC', 'CFLAGS', 'ARCH_FLAGS', 'CUDA_ARCH', 'NVCC_FLAGS', 'LDFLAGS'),
      str(root / 'gkylsoft/gkeyll/share/Makefile'))
    flags.update({'regression_' + key: observation_normalize(value, root) for key, value in regression.items()})
    flags_complete = flags_complete and bool(regression)
  compiler = shlex.split(effective.get('CC', config.get('CC', 'cc')))
  cpu = observation_probe(['sysctl', '-n', 'machdep.cpu.brand_string']) if sys.platform == 'darwin' else ''
  if not cpu:
    match = re.search(r'^(?:model name|Hardware)\s*:\s*(.+)', read_text('/proc/cpuinfo'), re.M)
    cpu = match.group(1) if match else ''
  gpu = observation_probe(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'])
  mpi_command = shlex.split(mpi) if mpi else [str(root / 'gkylsoft/openmpi/bin/mpiexec')]
  mpi_version = '' if Path(mpi_command[0]).name == 'srun' else observation_probe(mpi_command + ['--version']).split('\n')[0]
  if Path(mpi_command[0]).name == 'srun':
    mpi_version = next((key + '=' + os.environ[key] for key in
      ('CRAY_MPICH_VERSION', 'I_MPI_VERSION', 'OMPI_VERSION', 'MPICH_VERSION') if os.environ.get(key)), '')
    if not mpi_version:
      mpi_version = observation_probe(['mpichversion']).split('\n')[0] or observation_probe(['ompi_info', '--version']).split('\n')[0]
  return dict(compiler=observation_probe(compiler + ['--version']), flags=flags, flags_complete=flags_complete,
    cpu=cpu, gpu=sorted(set(gpu.splitlines())), architecture=platform.machine(), system=platform.system(),
    mpi=mpi_version, workers=workers,
    node=socket.gethostname(), runner=os.environ.get('GKEYLL_CI_RUNNER_ID', ''),
    profile=os.environ.get('GKEYLL_CI_CLUSTER', ''),
    platform=os.environ.get('CI_PLATFORM', os.environ.get('CI_CACHE_PLATFORM', '')),
    allocated_cpus=os.environ.get('SLURM_CPUS_PER_TASK', os.environ.get('CI_SLURM_CPUS_PER_TASK', '')),
    allocated_gpus=os.environ.get('SLURM_GPUS_PER_TASK', os.environ.get('CI_SLURM_GPUS_PER_TASK', '')))


def observation_inventory(root, step):
  source = root / 'gkeyll'
  if step == 'unit-test':
    settings = observation_make_variables(source, ('BUILD_DIR', 'KERNELS_DIR', 'USING_NVCC',
      'USING_MPI', 'USING_LUA', 'USING_NCCL', 'USING_CUDSS', 'USING_LAPACK_LITE'))
    selected, complete = [], bool(settings)
    for app in ('core', 'moments', 'vlasov', 'gyrokinetic', 'pkpm'):
      values = observation_make_variables(source / app, ('UNITS', 'LUA_TESTS'), 'Makefile-' + app,
        tuple(key + '=' + value for key, value in settings.items() if value))
      complete = complete and 'UNITS' in values
      names = shlex.split(values.get('UNITS', ''))
      if app == 'vlasov' and os.access(source / settings.get('BUILD_DIR', 'build') / 'gkeyll/gkeyll', os.X_OK):
        names += shlex.split(values.get('LUA_TESTS', ''))
      selected.extend(dict(name=app + '/' + Path(name).name, mode='unit', ranks=1, cuts='') for name in names)
    available = [str(p.relative_to(source)).removesuffix('.c').replace('/unit/', '/')
                 for p in sorted(source.glob('*/unit/ctest_*.c'))]
    available += ['vlasov/' + p.name for p in sorted(source.glob('vlasov/unit/lua/ltest_*.lua'))]
    return dict(complete=complete, selected=selected, available=available)
  if not (step.endswith('-regression') or step.endswith('-compile')):
    return dict(complete=False, selected=[], available=[])
  driver = root / 'gkylsoft/gkeyll/bin/gkeyll'
  args = [str(driver), '-S', 'runregression', 'list', '-c']
  if step.startswith('parallel'):
    args += ['--parallel']
  # The driver supplies its real ignore/platform selection and rank decomposition.
  try:
    result = subprocess.run(args, cwd=source, capture_output=True, text=True, errors='replace', timeout=60)
    listing, complete = result.stdout, result.returncode == 0
  except (OSError, subprocess.SubprocessError):
    listing, complete = '', False
  selected = [dict(name=name, ranks=int(ranks or 1), cuts=cuts or '') for name, ranks, cuts in
              re.findall(r'^\[c\]\s+(\S+)(?:\s+ranks=(\d+) cuts=\{([^}]*)\})?\s*$', listing, re.M)]
  return dict(complete=complete, selected=selected,
              available=[str(p.relative_to(source)).removesuffix('.c') for p in sorted(source.glob('*/creg/rt_*.c'))])


def observation_results(root, step, previous=None):
  tests, issues, guids = [], [], {}
  directory = root / 'gkylsoft/gkeyll-results'
  if step.startswith('parallel'):
    directory /= 'parallel-c-4'
  if not step.endswith('-regression'):
    return tests, issues, guids
  for layer in ('moments', 'vlasov', 'gyrokinetic', 'pkpm'):
    path = directory / layer / 'regressiondb'
    if not path.is_file():
      continue
    try:
      with contextlib.closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        meta = db.execute('SELECT guid,run_mode,ntotal FROM RegressionMeta ORDER BY rowid DESC LIMIT 1').fetchone()
        last = db.execute('SELECT guid FROM RegressionData ORDER BY rowid DESC LIMIT 1').fetchone()
        if not meta:
          continue
        guid, mode, total = meta
        guids[layer] = guid
        if previous is None:
          continue
        if guid == previous.get(layer) or (last and last[0] != guid):
          issues.append(layer + ': latest invocation unfinished or not newly recorded')
          continue
        rows = db.execute('SELECT name,test_type,status,runtime,runlog FROM RegressionData WHERE guid=?', (guid,)).fetchall()
      if len(rows) != total or len({(r[0], r[1]) for r in rows}) != len(rows):
        issues.append(layer + ': incomplete or duplicate results')
        continue
      if mode not in ('cpu_serial', 'cpu_parallel', 'gpu_serial', 'gpu_parallel'):
        issues.append(layer + ': unknown execution mode')
        continue
      for name, kind, status, runtime, log in rows:
        valid = isinstance(runtime, (float, int)) and not isinstance(runtime, bool) and math.isfinite(runtime) and runtime > 0
        classification = re.search(r'\nGKEYLL_COMPARISON_V1=(\w+)\s*$', log or '')
        tests.append(dict(name=name, type=kind, mode=mode, status=status,
                          seconds=runtime if valid else None, log=log or '',
                          comparison=classification.group(1) if classification else 'unknown'))
        if not valid and status in (-2, 0, 1):
          issues.append(name + ': execution time unavailable or invalid')
    except (sqlite3.Error, OSError, ValueError) as error:
      issues.append(layer + ': ' + str(error))
  return tests, issues, guids


def observation_warnings(text, root, step, owner=''):
  warnings = {}
  for number, line in enumerate(ANSI_ESCAPE.sub('', text).splitlines(), 1):
    marker = re.match(r'^\[C\] (?:Compiled|COMPILE FAILED) (\S+)', line)
    if marker:
      owner = marker.group(1)
    if not WARNING.search(line):
      continue
    compiler = bool(COMPILER_WARNING.match(line) or re.match(r'^\s*(?:cc|gcc|clang|nvcc|ld)(?:\S*)?:.*\bwarning\b', line, re.I))
    category = 'compiler' if compiler or step in ('unit-build', 'regression-build', 'install', 'serial-compile', 'parallel-compile') else 'runtime'
    message = observation_normalize(line.strip(), root)
    key = re.sub(r':\d+(?::\d+)?(?=:)|\(\d+(?:,\s*\d+)?\)(?=\s*:)|,\s*line\s+\d+(?=\s*:)', '', message)
    if category == 'runtime' and re.search(r'WARNING:\s*Time[- ]step', key, re.I):
      key = re.sub(r'(\bdt\s*=|\bnum_failures\s*=)\s*\S+', r'\1 <value>', key)
      key = re.sub(r'\b(?:step|t)\s*=\s*\S+', '<step/time>', key)
    identity = (category, owner, key)
    entry = warnings.setdefault(identity, dict(category=category, owner=owner, key=key, message=message,
                                               count=0, first_line=number, last_line=number))
    entry['count'] += 1
    entry['last_line'] = number
    if re.search(r'WARNING:\s*Time[- ]step', line, re.I):
      for field, expression in [('dt', r'\bdt\s*=\s*([^\s,]+)'), ('num_failures', r'\bnum_failures\s*=\s*([^\s,]+)')]:
        match = re.search(expression, line)
        try:
          value = float(match.group(1)) if match else float('nan')
          if math.isfinite(value):
            entry[field + '_min'] = min(entry.get(field + '_min', value), value)
            entry[field + '_max'] = max(entry.get(field + '_max', value), value)
        except ValueError:
          pass
  return list(warnings.values())


def observe_command(args):
  root = Path(args.root).resolve()
  directory = root / 'ci-observations'
  record = dict(version=OBSERVATION_VERSION, step=args.step, started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                complete=False, log_complete=False, exit_code=None, issues=[], tests=[])
  record_path = directory / (args.step + '.json')
  previous = {}
  try:
    if directory.is_symlink():
      raise ValueError('observation directory must not be a symlink')
    directory.mkdir(parents=True, exist_ok=True)
    record.update(context=observation_context(root, args.workers, args.mpi, args.step),
                  inventory=observation_inventory(root, args.step))
    _, _, previous = observation_results(root, args.step)
    record['previous_guids'] = previous
    observation_write(record_path, record)
  except Exception as error:
    record['issues'].append('Observation setup unavailable: ' + str(error))
    print('WARNING: observation setup unavailable: ' + str(error), file=sys.stderr)
  command = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
  if not command:
    raise ValueError('observe requires a command')
  # Store output independently of Jenkins workspace logs, including failures.
  log = None
  def close_log():
    nonlocal log
    stream, log = log, None
    if stream is not None:
      try:
        stream.close()
      except OSError as error:
        record['log_complete'] = False
        record['issues'].append('Observation log close failed: ' + str(error))

  started = time.monotonic()
  try:
    if directory.is_symlink():
      raise OSError('observation directory must not be a symlink')
    descriptor = os.open(directory / (args.step + '.log'), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    log = os.fdopen(descriptor, 'wb', buffering=0)
    record['log_complete'] = True
  except OSError as error:
    record['issues'].append('Observation log unavailable: ' + str(error))
    print('WARNING: observation log unavailable: ' + str(error), file=sys.stderr)
  try:
    if log is None:
      result = subprocess.call(command)
    else:
      with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        os.set_blocking(process.stdout.fileno(), False)
        with selectors.DefaultSelector() as selector:
          selector.register(process.stdout, selectors.EVENT_READ)
          drain_deadline = None
          while True:
            # Descendants can keep stdout open after the command exits. Bound
            # the final drain so the outer process guard can reach cleanup, even
            # if a surviving descendant continuously writes to the pipe.
            if process.poll() is not None and drain_deadline is None:
              drain_deadline = time.monotonic() + 0.25
            if drain_deadline is not None and time.monotonic() >= drain_deadline:
              record['log_complete'] = False
              record['issues'].append('Output remained open after command exit; stopped capture for descendant cleanup.')
              break
            if not selector.select(timeout=0.05):
              continue
            try:
              chunk = os.read(process.stdout.fileno(), 65536)
            except BlockingIOError:
              continue
            if not chunk:
              break
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            if log:
              try:
                written = log.write(chunk)
                if written != len(chunk):
                  raise OSError('short observation log write ({} of {} bytes)'.format(written, len(chunk)))
              except OSError as error:
                record['log_complete'] = False
                record['issues'].append('Observation log write failed: ' + str(error))
                print('WARNING: observation log write failed: ' + str(error), file=sys.stderr)
                close_log()
        result = process.wait()
  finally:
    close_log()
  try:
    if directory.is_symlink():
      raise ValueError('observation directory must not be a symlink')
    record.update(complete=result == 0, exit_code=result, elapsed_seconds=time.monotonic() - started)
    tests, issues, _ = observation_results(root, args.step, previous)
    record['tests'] = tests
    record['issues'].extend(issues)
    if args.step == 'unit-test':
      unit_path = os.environ.get('GKYL_UNIT_RESULTS', '')
      record['tests'] = [dict(name=layer + '/' + name, mode='unit', status=1 if status == 'PASS' else 0)
        for status, layer, name in re.findall(r'^(PASS|FAIL) (\w+): (\S+)\s*$', read_text(unit_path), re.M)] if unit_path else []
    observation_write(record_path, record)
  except Exception as error:
    print('WARNING: observation completion unavailable: ' + str(error), file=sys.stderr)
  return result if result >= 0 else 128 - result


def collect_observations(root):
  root = Path(root).resolve()
  value = dict(version=OBSERVATION_VERSION, revision=observation_probe(['git', '-C', str(root / 'gkeyll'), 'rev-parse', 'HEAD']),
               steps={}, issues=[])
  for step in OBSERVATION_STEPS:
    path = root / 'ci-observations' / (step + '.json')
    log_path = path.with_suffix('.log')
    if not (path.exists() or path.is_symlink() or log_path.exists() or log_path.is_symlink()):
      continue
    try:
      if path.is_symlink() or path.parent.is_symlink():
        raise ValueError('observation input must not be a symlink')
      if path.exists():
        record = json.loads(path.read_text())
      else:
        # A log proves capture started, but cannot establish completion, context,
        # or selection. Retain its diagnostics without making comparison claims.
        record = dict(version=OBSERVATION_VERSION, step=step, complete=False,
                      log_complete=False, exit_code=None, tests=[],
                      issues=['Observation metadata unavailable: step record is missing.'])
      if record.get('version') != OBSERVATION_VERSION or record.get('step') != step:
        raise ValueError('unsupported observation record')
      try:
        if log_path.is_symlink():
          raise OSError('observation log must not be a symlink')
        log_text = log_path.read_text(encoding='utf-8', errors='replace')
      except OSError as error:
        log_text = ''
        record['log_complete'] = False
        record.setdefault('issues', []).append('Observation log unavailable: ' + str(error))
      warnings = observation_warnings(log_text, root, step)
      for test in record.get('tests', []):
        warnings += observation_warnings(test.pop('log', ''), root, step, test['name'])
      # Per-test SQLite output is authoritative when the console also repeats it.
      distinct = {}
      for entry in warnings:
        identity = (entry['category'], entry['owner'], entry['key'])
        if identity not in distinct or entry['count'] > distinct[identity]['count']:
          distinct[identity] = entry
      record['warnings'] = list(distinct.values())
      value['steps'][step] = record
    except (ValueError, OSError, TypeError) as error:
      value['issues'].append(step + ': ' + str(error))
  if not value['steps']:
    value['issues'].append('Saved observations unavailable; this cache predates diagnostic collection or collection did not start.')
  return value


def export_observations(args):
  root = Path(args.root).resolve()
  saved = root / 'ci-observations.json'
  if args.reuse and saved.is_file():
    value = json.loads(saved.read_text())
    if value.get('version') != OBSERVATION_VERSION:
      raise ValueError('Unsupported saved observations; comparison unavailable')
  else:
    value = collect_observations(root)
  observation_write(args.output or saved, value)
  if args.logs_dir:
    destination = Path(args.logs_dir)
    if destination.is_symlink() or destination.parent.is_symlink():
      raise ValueError('observation export directory must not be a symlink')
    destination.mkdir(parents=True, exist_ok=True)
    for path in (root / 'ci-observations').iterdir() if (root / 'ci-observations').is_dir() else []:
      if path.stem not in OBSERVATION_STEPS or path.suffix not in ('.log', '.json'):
        continue
      if path.is_file() and not path.is_symlink():
        target = destination / path.name
        if target.is_symlink():
          target.unlink()
        shutil.copyfile(path, target)


def observation_compatible(left, right, timing=False):
  if not left or not right:
    return False
  keys = ['compiler', 'flags']
  if timing:
    keys += ['cpu', 'architecture', 'system', 'gpu', 'mpi', 'workers', 'allocated_cpus', 'allocated_gpus']
  if not left.get('compiler') or not left.get('flags_complete') or not right.get('flags_complete') or (timing and not left.get('cpu')):
    return False
  return all(left.get(key) == right.get(key) for key in keys)


def observation_sections():
  snapshots = {}
  issues = []
  for role in ('candidate', 'baseline'):
    try:
      value = json.loads(Path('ci-' + role + '-observations.json').read_text())
      if value.get('version') != OBSERVATION_VERSION or not isinstance(value.get('steps'), dict):
        raise ValueError('unsupported snapshot')
      expected = read_text('ci-' + role + '-commit.txt').strip()
      if expected and value.get('revision') != expected:
        raise ValueError('snapshot revision does not match this build')
      snapshots[role] = value
      issues += [role + ': ' + issue for issue in value.get('issues', [])]
    except (OSError, ValueError, TypeError) as error:
      snapshots[role] = {'steps': {}}
      issues.append(role + ': observations unavailable (' + str(error) + ')')
  full, preview = [], []
  counts = dict(compiler=0, runtime=0, slower=0, faster=0, slow=0, inventory=0)
  def safe(value):
    return str(value).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('|', '&#124;').replace('`', '&#96;').replace('\n', ' ')
  def section(title, headers, rows):
    if not rows:
      return
    def render(items):
      return '| ' + ' | '.join(headers) + ' |\n| ' + ' | '.join('---' for _ in headers) + ' |\n' + '\n'.join(
        '| ' + ' | '.join(safe(cell) for cell in row) + ' |' for row in items)
    full.append('## ' + title + '\n\n' + render(rows))
    bounded = []
    for row in rows[:20]:
      item = [str(cell) if len(str(cell)) <= 180 else str(cell)[:177] + '...' for cell in row]
      if bounded and len(render(bounded + [item])) > 2500:
        break
      bounded.append(item)
    note = '\n\n{} additional entries in `ci-report-details.md`.'.format(len(rows) - len(bounded)) if len(rows) > len(bounded) else ''
    preview.append('<details><summary>' + title + '</summary>\n\n' + render(bounded) + note + '\n\n</details>')
  candidate, baseline = snapshots['candidate']['steps'], snapshots['baseline']['steps']
  for category in ('compiler', 'runtime'):
    rows = []
    for step, record in candidate.items():
      before = baseline.get(step, {})
      compatible = before.get('complete') and before.get('log_complete') and observation_compatible(record.get('context'), before.get('context'))
      if not compatible:
        issues.append(step + ': ' + category + ' warning comparison unavailable (baseline incomplete or context incompatible)')
      prior = {(w['owner'], w['key']) for w in before.get('warnings', []) if w['category'] == category}
      for warning in record.get('warnings', []):
        if warning['category'] != category:
          continue
        identity = (warning['owner'], warning['key'])
        test = warning['owner']
        old_inventory = before.get('inventory', {})
        if test:
          if category == 'runtime' or before.get('tests'):
            previous_tests = {t['name'] for t in before.get('tests', []) if t['status'] in (-2, 1)}
          else:
            previous_tests = {t['name'] for t in old_inventory.get('selected', [])} if old_inventory.get('complete') else set()
          comparable = compatible and test in previous_tests
        else:
          comparable = compatible
        if comparable and identity in prior:
          continue
        new_test = test and old_inventory.get('complete') and test not in {t['name'] for t in old_inventory.get('selected', [])}
        label = 'New' if comparable else ('Newly selected test; no baseline counterpart' if new_test else 'Baseline comparison unavailable')
        if comparable:
          counts[category] += 1
        ranges = ', '.join('{}={:g}..{:g}'.format(key, warning[key + '_min'], warning[key + '_max'])
                           for key in ('dt', 'num_failures') if key + '_min' in warning)
        rows.append((step, test or 'step output', label, warning['count'], warning['message'], ranges))
    section('Compiler warnings' if category == 'compiler' else 'Runtime warnings',
            ['Step', 'Test', 'Comparison', 'Occurrences', 'Diagnostic', 'Observed range'], rows)
  inventory, changes, slow, context_rows = [], [], [], []
  all_timings = {'candidate': [], 'baseline': []}
  for role, records in (('candidate', candidate), ('baseline', baseline)):
    for step, record in records.items():
      context = record.get('context', {})
      issues += [role + '/' + step + ': ' + issue for issue in record.get('issues', [])]
      if not record.get('complete'):
        issues.append(role + '/' + step + ': step did not complete successfully')
      if not record.get('log_complete'):
        issues.append(role + '/' + step + ': complete diagnostic log unavailable')
      context_rows.append((role + ' @ ' + (snapshots[role].get('revision') or 'unknown'), step, record.get('started_utc', 'unknown'),
        context.get('runner', ''), context.get('node', 'unknown'), context.get('profile') or context.get('platform', ''),
        context.get('compiler', 'unknown'), json.dumps(context.get('flags', {}), sort_keys=True),
        context.get('cpu', 'unknown'), ', '.join(context.get('gpu', [])) or 'none recorded',
        context.get('mpi', ''), context.get('workers', 'unknown'), context.get('allocated_cpus', ''), context.get('allocated_gpus', '')))
      selected = {t['name']: t for t in record.get('inventory', {}).get('selected', [])}
      for test in record.get('tests', []):
        seconds = test.get('seconds')
        completed = test['status'] in (-2, 1) or (test['status'] == 0 and test.get('comparison') in ('numerical', 'layout'))
        if not completed or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
          continue
        status = {-2: 'Baseline created', 0: 'Output layout change' if test.get('comparison') == 'layout' else 'Numerical difference', 1: 'Passed'}[test['status']]
        item = (role, test['name'], test['mode'], selected.get(test['name'], {}).get('ranks', '?'), round(seconds, 3), status)
        all_timings[role].append(item)
        if seconds >= 60:
          slow.append(item)
  for step, record in candidate.items():
    if step not in ('unit-test', 'serial-regression', 'parallel-regression'):
      continue
    before = baseline.get(step, {})
    now_inventory, old_inventory = record.get('inventory', {}), before.get('inventory', {})
    selected = {t['name']: t for t in now_inventory.get('selected', [])}
    old_selected = {t['name']: t for t in old_inventory.get('selected', [])}
    tests = {t['name']: t for t in record.get('tests', [])}
    old_tests = {t['name']: t for t in before.get('tests', [])}
    if now_inventory.get('complete') and old_inventory.get('complete'):
      for name in sorted(selected.keys() - old_selected.keys()):
        inventory.append((step, name, 'Newly selected' if name in old_inventory.get('available', []) else 'Added'))
      for name in sorted(old_selected.keys() - selected.keys()):
        inventory.append((step, name, 'Excluded or not selected on this platform' if name in now_inventory.get('available', []) else 'Removed'))
      for name in sorted(selected):
        if name in old_selected and selected[name] != old_selected[name]:
          inventory.append((step, name, 'Execution mode/rank decomposition changed'))
    else:
      issues.append(step + ': inventory comparison unavailable (selection not recorded)')
    for name in sorted(selected):
      if name not in tests:
        inventory.append((step, name, 'Selected but no completed result recorded'))
      elif tests[name]['status'] == -1:
        inventory.append((step, name, 'Skipped'))
    if not observation_compatible(record.get('context'), before.get('context'), timing=True):
      if step != 'unit-test':
        issues.append(step + ': relative timings unavailable (missing or incompatible measurement context)')
      continue
    for name in sorted(tests.keys() & old_tests.keys()):
      now, old = tests[name], old_tests[name]
      if now['status'] not in (-2, 1) or old['status'] not in (-2, 1) or now.get('mode') != old.get('mode'):
        continue
      context = record.get('context', {})
      if (now.get('mode', '').startswith('gpu_') and not context.get('gpu')) or (now.get('mode', '').endswith('_parallel') and not context.get('mpi')):
        issues.append(step + ': relative timings unavailable (GPU model or MPI implementation not recorded)')
        continue
      if name not in selected or name not in old_selected or selected[name] != old_selected[name]:
        continue
      cand, base = now.get('seconds'), old.get('seconds')
      if not all(isinstance(n, (float, int)) and math.isfinite(n) and n > 0 for n in (cand, base)):
        continue
      if abs(cand - base) >= 10 and max(cand, base) >= 2 * min(cand, base):
        counts['slower' if cand > base else 'faster'] += 1
        changes.append((name, now['mode'], selected[name].get('ranks', 1), round(base, 3), round(cand, 3),
                        round(cand - base, 3), round(cand / base, 3), 'Slower' if cand > base else 'Faster'))
  counts['slow'], counts['inventory'] = len(slow), len(inventory)
  section('Regression timing changes (observed)', ['Test', 'Mode', 'Ranks', 'Baseline s', 'Candidate s', 'Change s', 'Ratio', 'Observation'],
          sorted(changes, key=lambda row: -abs(row[5])))
  section('Slow regressions (at least 60 seconds)', ['Revision', 'Test', 'Mode', 'Ranks', 'Seconds', 'Status'], sorted(slow, key=lambda row: -row[4]))
  for role in ('candidate', 'baseline'):
    section('20 slowest ' + role + ' regressions', ['Revision', 'Test', 'Mode', 'Ranks', 'Seconds', 'Status'],
            sorted(all_timings[role], key=lambda row: -row[4])[:20])
  section('Test inventory changes', ['Suite', 'Test', 'Observation'], inventory)
  section('Comparison context', ['Revision', 'Step', 'Measured UTC', 'Runner', 'Node', 'Platform/profile', 'Compiler', 'Flags', 'CPU', 'GPU', 'MPI', 'Workers', 'Allocated CPUs', 'Allocated GPUs'], context_rows)
  section('Comparison limitations', ['Detail'], [(issue,) for issue in sorted(set(issues))])
  summary = ('**Advisory observations:** {compiler} new compiler warnings; {runtime} new runtime warnings; '
             '{slower} slower / {faster} faster regressions; {slow} slow measurements; {inventory} inventory changes.').format(**counts)
  if issues:
    summary += ' Some comparisons are unavailable; see limitations.'
  note = ('Timing alerts require at least 2× and 10 seconds difference. These are single-run observations, not statistical findings. '
          'Cached baseline measurements retain their original date and may reflect different system load. '
          'Advisories do not change CI pass/fail. Complete diagnostics and context: `ci-report-details.md` and observation artifacts.')
  Path('ci-report-details.md').write_text(summary + '\n\n' + note + '\n\n' + '\n\n'.join(full) + '\n', encoding='utf-8')
  return summary + '\n\n' + note + '\n\n' + '\n\n'.join(preview)


# ---- main ------------------------------------------------------------------

def main(argv):
  if argv and argv[0] == 'acknowledgments':
    import importlib.util
    path = Path(__file__).resolve().with_name('acknowledgments.py')
    spec = importlib.util.spec_from_file_location('ci_acknowledgments', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main(argv[1:])
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = parser.add_subparsers(dest="command", required=True)

  build = sub.add_parser("build", help="write the Markdown report from workspace artifacts")
  build.add_argument("--platform", required=True, help="CI platform name, e.g. personal, team, stellar_cpu")
  build.add_argument("--context", required=True, help="GitHub status context this report belongs to")
  build.add_argument("--result", required=True, choices=sorted(STATE_LABEL))
  build.add_argument("--pr", default="", help="pull-request number, if the run tests a PR")
  build.add_argument("--output", default="ci-report.md")
  build.add_argument("--github-reporting", action="store_true", help="record that GitHub publication is enabled")
  build.set_defaults(func=build_report)

  for command in ("pr-base", "behind-count"):
    read = sub.add_parser(command, help="read required public repository metadata")
    read.add_argument("--authenticated", action="store_true", help="use the explicitly bound App token")
    if command == "pr-base":
      read.add_argument("--pr", required=True)
    else:
      read.add_argument("--baseline", required=True)
      read.add_argument("--candidate", required=True)
    read.set_defaults(func=repository_read)

  for command in ("start", "publish"):
    publish = sub.add_parser(command, help="create or complete this build's Check run")
    publish.add_argument("--report", default="ci-report.md")
    publish.add_argument("--commit", required=True)
    publish.add_argument("--context", default="")
    publish.add_argument("--pr", default="")
    publish.add_argument("--platform", required=True, choices=("personal", "team", "slurm"))
    publish.add_argument("--result", default="failure", choices=("success", "failure", "cancelled", "timed_out"))
    publish.add_argument("--repo", default=DEFAULT_REPO)
    publish.set_defaults(func=publish_report)

  observe = sub.add_parser('observe', help='capture advisory observations around a build/test command')
  observe.add_argument('--root', required=True)
  observe.add_argument('--step', required=True, choices=OBSERVATION_STEPS)
  observe.add_argument('--workers', type=int, default=1)
  observe.add_argument('--mpi', default='')
  observe.add_argument('arguments', nargs=argparse.REMAINDER)
  observe.set_defaults(func=observe_command)
  observations = sub.add_parser('observations', help='save or export a revision observation snapshot')
  observations.add_argument('--root', required=True)
  observations.add_argument('--output')
  observations.add_argument('--logs-dir')
  observations.add_argument('--reuse', action='store_true')
  observations.set_defaults(func=export_observations)
  args = parser.parse_args(argv)
  try:
    return args.func(args)
  except (RuntimeError, ValueError) as err:
    parser.exit(1, str(err) + "\n")


if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
