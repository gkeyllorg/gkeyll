#!/usr/bin/env python3
"""Build CI Markdown artifacts and publish build-specific GitHub Check runs.

Only run authenticated commands from trusted CI code. GITHUB_TOKEN is a
short-lived App installation token, bound separately for each API operation.
"""

import argparse
import datetime
import email.utils
import json
import os
import re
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
    if result == "success":
        count = sum(int(first(read_kv(path), 'c_regression_acknowledged', '0')) for path in regression_files)
        return ("Passed with {} acknowledged numerical difference(s).".format(count) if count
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
  observed, acknowledged = {}, set()
  for path in summary_paths:
    data = read_kv(path)
    acknowledged.update(data.get('c_regression_acknowledged_test', []))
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
        states.append('Numerical differences acknowledged')
      if any(status == 'pass' for status, kind in results):
        states.append('Passed')
      if any(status in ('skip', 'create') for status, kind in results):
        states.append('Not executed for comparison')
      if any(status == 'fail' and kind not in ('numerical', 'no_baseline') or status in ('crash', 'timeout', 'compile_fail', 'no_output') for status, kind in results):
        states.append('Failure cannot be acknowledged')
      outcome = '; '.join(states) or 'See regression results'
    escape = lambda text: str(text).replace('|', '&#124;').replace('\n', ' ').replace('<', '&lt;').replace('>', '&gt;')
    lines.append('| {} | {} | {} |'.format(code(name), escape(entry['reason'] or 'Unspecified'), outcome))
  lines.append('Exact input, effective list, and revision provenance are archived as `ci-ok2fail*` artifacts.')
  return '\n'.join(lines)


def build_report(args):
    selection = read_kv("ci-selection.txt")
    preflight = read_kv("ci-baseline-preflight.txt")
    cache = read_kv("ci-baseline-cache.txt")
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

  args = parser.parse_args(argv)
  try:
    args.func(args)
  except (RuntimeError, ValueError) as err:
    parser.exit(1, str(err) + "\n")


if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
