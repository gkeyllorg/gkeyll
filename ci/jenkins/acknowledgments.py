#!/usr/bin/env python3
"""Validate, publish and freeze CI acknowledgments. Comments are data, never code."""
import argparse
import base64
import urllib.request
import urllib.error
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.parse

REPO = 'gkeyllorg/gkeyll'
LIMIT = 32768
SHA = re.compile(r'[0-9a-f]{40}')
NAME = re.compile(r'(?:(?:moments|vlasov|gyrokinetic|pkpm)/(?:creg/)?)?[A-Za-z0-9_][A-Za-z0-9_.-]*')
MARKER = '```gkeyll-ok2fail'


def entries(text):
  if len(text.encode('utf-8')) > LIMIT or '\x00' in text:
    raise ValueError('acknowledgment input must be UTF-8 text of at most 32 KiB, without NUL bytes')
  result = {}
  for number, line in enumerate(text.splitlines(), 1):
    name, _, reason = line.partition('#')
    name, reason = name.strip(), reason.strip()
    if not name:
      continue
    if not NAME.fullmatch(name):
      raise ValueError('invalid test name on line {}: {}'.format(number, name))
    if name in result and result[name] != reason:
      raise ValueError('conflicting reasons for ' + name)
    result[name] = reason
  return [{'test': name, 'reason': reason} for name, reason in sorted(result.items())]


def read_input(path):
  with open(path, 'rb') as stream:
    raw = stream.read(LIMIT + 1)
  text = raw.decode('utf-8')
  entries(text)
  return text


def revision(value):
  if not SHA.fullmatch(value):
    raise ValueError('expected a full lowercase commit SHA')
  return value


def block(candidate, baseline, text):
  entries(text)
  return ('### Gkeyll CI acknowledgments\n\n' + MARKER + '\nversion=1\n'
          'candidate={}\nbaseline={}\n\n{}\n```\n').format(
            revision(candidate), revision(baseline), text.rstrip())


def parse_comment(body):
  if body.count(MARKER) != 1:
    raise ValueError('expected exactly one gkeyll-ok2fail block')
  match = re.search(r'^```gkeyll-ok2fail\r?\nversion=1\r?\ncandidate=([0-9a-f]{40})\r?\nbaseline=([0-9a-f]{40})\r?\n\r?\n(.*?)^```[ \t]*$', body, re.M | re.S)
  if not match:
    raise ValueError('malformed acknowledgment block')
  candidate, baseline, text = match.groups()
  return candidate, baseline, text, entries(text)


def snapshot(candidate, baseline, text='', source='none', **extra):
  value = dict(version=1, candidate=revision(candidate), baseline=revision(baseline),
               source=source, raw=text, entries=entries(text), warnings=[], complete=True)
  value.update(extra)
  # Provenance changes count too, but unrelated prose outside the block does not.
  identity = {k: value.get(k) for k in ('candidate', 'baseline', 'source', 'entries', 'comment_id', 'author')}
  value['digest'] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
  return value


class RequestBudgetExhausted(RuntimeError):
  pass


class GitHub:
  def __init__(self, authenticated=False, developer=False, cache=None, budget=None):
    self.developer = developer
    self.token = os.environ.get('GITHUB_TOKEN') if authenticated else None
    if authenticated and not self.token:
      raise RuntimeError('GITHUB_TOKEN is not set')
    self.permissions = {}
    self.cache = cache
    self.budget = budget

  def request(self, method, path, payload=None):
    if self.developer:
      command = ['gh', 'api', '--method', method, path, '-H', 'Accept: application/vnd.github+json']
      if payload is not None:
        command += ['--input', '-']
      process = subprocess.run(command, input=json.dumps(payload) if payload is not None else None,
                               text=True, capture_output=True, timeout=90)
      if process.returncode:
        raise RuntimeError('GitHub CLI request failed; check gh auth status and repository permissions: ' + process.stderr.strip())
      return json.loads(process.stdout) if process.stdout.strip() else None
    if self.budget is not None:
      if self.budget <= 0:
        raise RequestBudgetExhausted('scan request budget exhausted; remaining PRs will be scanned later')
      self.budget -= 1
    # Load the sibling trusted reporter explicitly; never search the candidate PYTHONPATH.
    here = Path(__file__).resolve().parent
    path_to_reporter = here / '_trusted_github_report.py'
    if not path_to_reporter.exists():
      path_to_reporter = here / 'github_report.py'
    spec = importlib.util.spec_from_file_location('ci_report_http', path_to_reporter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cached = self.cache.setdefault(path, {}) if self.cache is not None and method == 'GET' else None
    value = module.api(method, 'https://api.github.com/' + path, self.token, payload, cache=cached)[0]
    if cached and cached.get('remaining') is not None and int(cached['remaining']) <= 10:
      self.budget = 0
    return value

  def pages(self, path):
    result = []
    for page in range(1, 101):
      batch = self.request('GET', path + ('&' if '?' in path else '?') + 'per_page=100&page=' + str(page))
      if not isinstance(batch, list):
        raise RuntimeError('GitHub returned an invalid comment list')
      result.extend(batch)
      if len(batch) < 100:
        return result
    raise RuntimeError('GitHub pagination limit reached; refusing a partial list')

  def writer(self, user):
    if user not in self.permissions:
      if not self.token and not self.developer:
        raise RuntimeError('cannot verify repository write access without authentication; use an explicit file')
      data = self.request('GET', 'repos/' + REPO + '/collaborators/' + urllib.parse.quote(user, safe='') + '/permission')
      self.permissions[user] = data.get('permission') in ('write', 'admin')
    return self.permissions[user]


def select_comments(api, comments, candidate, baseline, pr_author=None):
  for comment in sorted(comments, key=lambda c: (c.get('updated_at', ''), c['id']), reverse=True):
    body = comment.get('body') or ''
    if MARKER not in body:
      continue
    user = comment.get('user') or {}
    author = user.get('login', '')
    # A clearly different pair cannot affect this run, even if its author cannot be verified.
    try:
      pair_candidate, pair_baseline, raw, parsed = parse_comment(body)
    except ValueError:
      if user.get('id') == pr_author or api.writer(author):
        # Definitive invalid input revokes the list; unlike an unavailable lookup,
        # it must participate in team change detection and block older comments.
        return snapshot(candidate, baseline, warnings=[
          'Malformed authorized acknowledgment; running strictly: ' + comment.get('html_url', 'unknown comment')])
      continue
    if (pair_candidate, pair_baseline) != (candidate, baseline):
      continue
    if not (user.get('id') == pr_author or api.writer(author)):
      continue
    return snapshot(candidate, baseline, raw, 'pr-comment' if pr_author is not None else 'commit-comment',
                    comment_id=comment['id'], comment_url=comment['html_url'], author=author,
                    author_id=user['id'], updated_at=comment['updated_at'],
                    authorization='pr-author' if user['id'] == pr_author else 'repository-write')
  return None


def discover(api, candidate, baseline, pr=''):
  try:
    root = 'repos/' + REPO
    if pr:
      metadata = api.request('GET', root + '/pulls/' + str(pr))
      result = select_comments(api, api.pages(root + '/issues/' + str(pr) + '/comments'),
                               candidate, baseline, metadata['user']['id'])
      if result is not None:
        return result
    result = select_comments(api, api.pages(root + '/commits/' + candidate + '/comments'), candidate, baseline)
    return result if result is not None else snapshot(candidate, baseline)
  except RequestBudgetExhausted as error:
    return snapshot(candidate, baseline, warnings=[str(error)], complete=False, budget_exhausted=True)
  except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
    return snapshot(candidate, baseline, warnings=['Comment lookup incomplete; running strictly: ' + str(error)], complete=False)


def atomic_text(path, text):
  descriptor, temporary = tempfile.mkstemp(prefix='.ci-ack-', dir=path.parent)
  try:
    with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
      stream.write(text)
    os.replace(temporary, path)
  finally:
    if os.path.exists(temporary):
      os.unlink(temporary)


def save(value, output):
  # Replace inodes rather than following links inherited from a candidate checkout.
  atomic_text(Path(output), json.dumps(value, indent=2) + '\n')
  target = Path(output).parent
  atomic_text(target / 'ci-ok2fail-input.txt', value['raw'])
  atomic_text(target / 'ci-ok2fail-effective.txt', ''.join(
    item['test'] + ' # ' + item['reason'] + '\n' for item in value['entries']))
  for warning in value['warnings']:
    print('WARNING: ' + warning, file=sys.stderr)


def publish(args):
  api = GitHub(developer=True)
  root = 'repos/' + REPO
  user = api.request('GET', 'user')
  text = read_input(args.ok2fail)
  if args.pr:
    pr = api.request('GET', root + '/pulls/' + args.pr)
    candidate, baseline = pr['head']['sha'], pr['base']['sha']
    if user['id'] != pr['user']['id'] and not api.writer(user['login']):
      raise ValueError('only the PR author or a repository writer may publish this acknowledgment')
    collection, updates = root + '/issues/' + args.pr + '/comments', root + '/issues/comments/'
  else:
    if not args.baseline_ref:
      raise ValueError('--commit requires --baseline-ref')
    if not api.writer(user['login']):
      raise ValueError('commit comments require repository write access')
    candidate = api.request('GET', root + '/commits/' + urllib.parse.quote(args.commit, safe=''))['sha']
    baseline = api.request('GET', root + '/commits/' + urllib.parse.quote(args.baseline_ref, safe=''))['sha']
    collection, updates = root + '/commits/' + candidate + '/comments', root + '/comments/'
  own = [c for c in api.pages(collection) if c['user']['id'] == user['id'] and MARKER in (c.get('body') or '')]
  body = block(candidate, baseline, text)
  if own:
    latest = max(own, key=lambda c: (c['updated_at'], c['id']))
    result = api.request('PATCH', updates + str(latest['id']), {'body': body})
  else:
    result = api.request('POST', collection, {'body': body})
  print(result['html_url'])


def submit(args):
  command = args.arguments
  if command and command[0] == '--':
    command = command[1:]
  selected, filtered = None, []
  index = 0
  while index < len(command):
    item = command[index]
    if item == '--ok2fail':
      if selected is not None:
        raise ValueError('--ok2fail may only be supplied once')
      selected = str(Path(__file__).resolve().parent / 'expected_regression_diffs.txt')
      if index + 1 < len(command) and not command[index + 1].startswith('--'):
        index += 1
        selected = command[index]
    else:
      filtered.append(item)
    index += 1
  if selected is None:
    raise ValueError('missing --ok2fail')
  raw = read_input(selected)
  with tempfile.TemporaryDirectory(prefix='gkeyll-ok2fail-') as directory:
    path = Path(directory) / 'acknowledgments.txt'
    path.write_text(raw, encoding='utf-8')
    environment = dict(os.environ, GKEYLL_CI_OK2FAIL_UPLOAD=str(path))
    return subprocess.call(filtered, env=environment)


class Jenkins:
  """Read-only Jenkins access. Only the trusted Pipeline schedules builds."""
  def __init__(self, url, auth_file):
    self.url = url.rstrip('/')
    self.auth = base64.b64encode(Path(auth_file).read_text().strip().encode()).decode()

  def get(self, path, optional=False):
    request = urllib.request.Request(self.url + path, headers={'Authorization': 'Basic ' + self.auth})
    try:
      with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)
    except urllib.error.HTTPError as error:
      if optional and error.code == 404:
        return None
      raise


def job_path(name):
  return ''.join('/job/' + urllib.parse.quote(part, safe='') for part in name.split('/'))


def parameters(build):
  return {p['name']: p.get('value') for action in build.get('actions', []) for p in action.get('parameters', [])}


def build_snapshot(build):
  raw = parameters(build).get('GKEYLL_CI_OK2FAIL_SNAPSHOT')
  if raw:
    try:
      return json.loads(raw)
    except (ValueError, TypeError):
      pass
  return None


def scan(args):
  jenkins = Jenkins(args.jenkins_url, args.auth_file)
  previous = jenkins.get(job_path(args.scan_job) + '/lastSuccessfulBuild/artifact/ci-ack-scan-state.json', optional=True)
  state = previous or {'version': 1, 'cursor': '', 'prs': {}, 'cache': {}}
  scan_budget = 200 if args.authenticated else 10
  api = GitHub(args.authenticated, cache=state['cache'], budget=scan_budget)
  folder = jenkins.get(job_path(args.root_job) + '/api/json?tree=jobs[name]')
  numbers = sorted([job['name'][3:] for job in folder['jobs'] if re.fullmatch(r'PR-[1-9][0-9]*', job['name'])], key=int)
  if state['cursor'] in numbers:
    index = numbers.index(state['cursor']) + 1
    numbers = numbers[index:] + numbers[:index]
  queue = jenkins.get('/queue/api/json?tree=items[task[url],actions[parameters[name,value]]]')['items']
  output = Path('ci-ack-scan')
  output.mkdir(exist_ok=True)
  actions = []
  warnings = []
  for number in numbers:
    if api.budget <= 0:
      break
    previous_cursor, starting_budget = state['cursor'], api.budget
    state['cursor'] = number
    try:
      pr = api.request('GET', 'repos/' + REPO + '/pulls/' + number)
      if pr['state'] != 'open' or pr['base']['ref'] != 'main':
        state['prs'].pop(number, None)
        continue
      candidate, baseline = revision(pr['head']['sha']), revision(pr['base']['sha'])
      selected = discover(api, candidate, baseline, number)
      if selected.get('budget_exhausted'):
        raise RequestBudgetExhausted(selected['warnings'][0])
      if not selected['complete']:
        warnings.extend(selected['warnings'])
        continue
      child = job_path(args.root_job + '/PR-' + number)
      builds = jenkins.get(child + '/api/json?tree=builds[number,building,actions[parameters[name,value]]]')['builds']
      active = []
      pending_inputs = False
      for queued in queue:
        task_path = urllib.parse.urlsplit(queued['task']['url']).path.rstrip('/')
        if task_path.endswith(child):
          frozen = build_snapshot(queued)
          if frozen:
            active.append(frozen)
          else:
            pending_inputs = True
      latest = None
      for build in builds[:20]:
        frozen = build_snapshot(build)
        if frozen and build['building']:
          active.append(frozen)
        if frozen and latest is None:
          latest = frozen
        artifact = jenkins.get(child + '/' + str(build['number']) + '/artifact/ci-ok2fail.json', optional=True)
        if build['building'] and not frozen:
          if artifact:
            active.append(artifact)
          else:
            pending_inputs = True
        if artifact:
          if latest is None and artifact.get('source') != 'file':
            latest = artifact
      # Ordinary branch-triggered builds freeze at preflight, not at enqueue.
      # Wait for their archived inputs before deciding whether another run is needed.
      if pending_inputs:
        continue
      same = lambda value: value and (value.get('candidate'), value.get('baseline'), value.get('digest')) == (candidate, baseline, selected['digest'])
      # Do not treat an old historical match as a queued/current result: changes may
      # return to a previous list, and still need a new run after the intervening list.
      active_match = any(same(item) for item in active)
      old = state['prs'].get(number)
      changed = (isinstance(old, dict) and old.get('candidate') == candidate and old.get('baseline') == baseline
                 and old.get('digest') != selected['digest'])
      needed = changed or (selected['source'] != 'none' and not same(latest))
      if latest and latest.get('candidate') == candidate and latest.get('baseline') == baseline and not same(latest):
        needed = True
      # A newly indexed ordinary build with no comment needs no duplicate strict run.
      if needed and not active_match and not same(latest):
        selected['pr'] = number
        # The queue parameter carries raw input once; entries are derived at restore.
        transport = {key: value for key, value in selected.items() if key != 'entries'}
        (output / (number + '.json')).write_text(json.dumps(transport), encoding='utf-8')
        actions.append('{}\t{}\t{}'.format(number, candidate, baseline))
      state['prs'][number] = {key: selected[key] for key in ('candidate', 'baseline', 'digest')}
    except RequestBudgetExhausted as error:
      # Retry an interrupted PR with a fresh budget. If even the full budget was
      # insufficient, advance so that a very large PR cannot block all others.
      if starting_budget < scan_budget:
        state['cursor'] = previous_cursor
      warnings.append('PR #{} scan deferred: {}'.format(number, error))
      break
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
      warnings.append('PR #{} scan deferred: {}'.format(number, error))
  # Bound cached history to currently discovered PRs and relevant commit endpoints.
  current = set(numbers)
  state['prs'] = {key: value for key, value in state['prs'].items() if key in current}
  if len(state['cache']) > 2000:
    state['cache'] = {}  # Cache eviction affects bandwidth, never selection correctness.
  Path('ci-ack-scan-state.json').write_text(json.dumps(state), encoding='utf-8')
  Path('ci-ack-scan-plan.txt').write_text('\n'.join(actions) + ('\n' if actions else ''), encoding='utf-8')
  for warning in warnings:
    print('WARNING: ' + warning)
  print('Acknowledgment scan: {} rerun(s) selected'.format(len(actions)))


def check_usage():
  value = json.loads(Path('ci-ok2fail.json').read_text())
  names = set()
  for path in map(Path, ('ci-regression-summary.txt', 'ci-serial-regression-summary.txt', 'ci-parallel-regression-summary.txt')):
    if not path.exists():
      continue
    for line in path.read_text().splitlines():
      if line.startswith('c_regression_observed='):
        names.add(line.split('=', 1)[1].split('|', 1)[0])
  for entry in value['entries']:
    matches = [name for name in names if entry['test'] in (name, name.split('/')[0] + '/' + name.split('/')[-1], name.split('/')[-1])]
    if len(matches) > 1:
      raise ValueError('ambiguous acknowledgment {}; use layer-qualified names: {}'.format(entry['test'], ', '.join(sorted(matches))))


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  sub = parser.add_subparsers(dest='command', required=True)
  pub = sub.add_parser('publish')
  target = pub.add_mutually_exclusive_group(required=True)
  target.add_argument('--pr')
  target.add_argument('--commit')
  pub.add_argument('--baseline-ref')
  pub.add_argument('--ok2fail', nargs='?', const=str(Path(__file__).resolve().parent / 'expected_regression_diffs.txt'), required=True)
  send = sub.add_parser('submit')
  send.add_argument('arguments', nargs=argparse.REMAINDER)
  freeze = sub.add_parser('freeze')
  freeze.add_argument('--candidate', required=True)
  freeze.add_argument('--baseline', required=True)
  freeze.add_argument('--pr', default='')
  freeze.add_argument('--file')
  freeze.add_argument('--snapshot')
  freeze.add_argument('--authenticated', action='store_true')
  freeze.add_argument('--output', default='ci-ok2fail.json')
  sub.add_parser('check-usage')
  polling = sub.add_parser('scan')
  for flag in ('jenkins-url', 'auth-file', 'root-job', 'scan-job'):
    polling.add_argument('--' + flag, required=True)
  polling.add_argument('--authenticated', action='store_true')
  args = parser.parse_args(argv)
  try:
    if args.command == 'publish':
      if args.pr and (not re.fullmatch(r'[1-9][0-9]*', args.pr) or args.baseline_ref):
        raise ValueError('--pr must be positive and cannot be combined with --baseline-ref')
      publish(args)
    elif args.command == 'check-usage':
      check_usage()
    elif args.command == 'scan':
      scan(args)
    elif args.command == 'submit':
      return submit(args)
    else:
      revision(args.candidate)
      revision(args.baseline)
      if args.file is not None:
        value = snapshot(args.candidate, args.baseline, read_input(args.file), 'file')
      elif args.snapshot:
        value = json.loads(Path(args.snapshot).read_text())
        if value['candidate'] != args.candidate or value['baseline'] != args.baseline:
          raise ValueError('scheduled acknowledgment snapshot does not match tested revisions')
        value.setdefault('entries', entries(value['raw']))
        if value['entries'] != entries(value['raw']):
          raise ValueError('invalid scheduled acknowledgment snapshot')
      else:
        value = discover(GitHub(args.authenticated), args.candidate, args.baseline, args.pr)
      save(value, args.output)
  except KeyboardInterrupt:
    return 130
  except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
    parser.exit(2, 'ERROR: ' + str(error) + '\n')
  return 0


if __name__ == '__main__':
  sys.exit(main())
