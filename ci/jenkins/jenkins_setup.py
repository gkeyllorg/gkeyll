#!/usr/bin/env python3
"""Terminal configuration for dedicated Gkeyll Jenkins controllers."""
import argparse
import base64
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import subprocess
import sys
import tempfile
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
COMMON = {
  'JENKINS_HOME': '', 'JAVA_HOME': '', 'JENKINS_URL': '', 'JENKINS_PORT': '8080',
  'JENKINS_JOB': '', 'JENKINS_SESSION': '', 'JENKINS_CLI_AUTH_FILE': '', 'GKEYLL_CI_ROOT': '',
  'GKEYLL_CI_RUNNER_ID': '', 'GKEYLL_CI_CLUSTER': '', 'GKEYLL_CI_TRUSTED_REF': 'main',
  'CI_JENKINS_LOCAL_URL': '', 'CI_JENKINS_READ_AUTH_FILE': '',
}
SETUP = {
  'GITHUB_APP_ID': '', 'GITHUB_APP_OWNER': 'gkeyllorg', 'GITHUB_APP_PRIVATE_KEY_FILE': '',
  'ADMIN_USER': 'ci-admin', 'ADMIN_PASSWORD_FILE': '', 'GITHUB_USER': '',
  'GITHUB_TOKEN_FILE': '', 'EXECUTORS': '1', 'WORK_DIR': '', 'TOOLCHAIN_PATH': '',
  'SERVICE_MANAGER': 'brew' if sys.platform == 'darwin' else 'systemd',
  'SERVICE_NAME': 'jenkins-lts' if sys.platform == 'darwin' else 'jenkins',
  'NODE_NAME': 'gkeyll-agent', 'AGENT_HOST': '', 'AGENT_PORT': '22',
  'AGENT_USER': '', 'AGENT_KEY_FILE': '', 'AGENT_PASSPHRASE_FILE': '',
  'AGENT_HOST_KEY_FILE': '', 'AGENT_JAVA': '', 'SCAN_MINUTES': '15',
}
BUILD = ('NODE_LABEL', 'MKDEPS_SCRIPT', 'CONFIGURE_SCRIPT', 'GITHUB_CREDENTIAL_ID',
         'BUILD_JOBS', 'REGRESSION_JOBS', 'MPI_HOME', 'MPIEXEC', 'STATUS_CONTEXT')
KNOWN = set(COMMON) | {'GKEYLL_CI_SETUP_' + k for k in SETUP}
KNOWN |= {'PERSONAL_' + k for k in BUILD}
KNOWN |= {'TEAM_WORKSTATION_' + k for k in BUILD if k != 'MPI_HOME'} | {'WORKSTATION_MPI_HOME'}
# Profile settings keep their existing schema and validator.
import slurm_config
KNOWN |= {'SLURM_CI_NODE_LABEL', 'SLURM_CI_GITHUB_CREDENTIAL_ID'}
KNOWN |= {'SLURM_CI_' + k for k in (*slurm_config.DEFAULTS, *slurm_config.ARRAYS)}


class ControllerUnavailable(RuntimeError):
  """The prepared controller has not become reachable yet."""


def require(ok, message):
  if not ok:
    raise ValueError(message)


def protected(path, missing=False):
  p = Path(path)
  require(not p.is_symlink(), f'protected path must not be a symlink: {p}')
  if not p.exists() and missing:
    parent = p.parent
    while not parent.exists():
      parent = parent.parent
    require(parent.stat().st_uid == os.getuid() and not parent.stat().st_mode & 0o022,
            f'unsafe parent directory: {parent}')
    return p
  s = p.stat()
  require(s.st_uid == os.getuid() and not s.st_mode & 0o077,
          f'expected owner-only permissions: {p}')
  return p


def write_private(path, value):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
  protected(path, missing=True)
  fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.setup-')
  try:
    with os.fdopen(fd, 'w') as stream:
      stream.write(value)
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(temporary, path)
  finally:
    if os.path.exists(temporary):
      os.unlink(temporary)


def save(path, value):
  write_private(path, json.dumps(value, indent=2) + '\n')


def selection(mode):
  return Path.home() / '.config/gkeyll/jenkins' / f'{mode}.selection.json'


def load_config(path, mode, environ=None):
  env = dict(os.environ if environ is None else environ)
  path = protected(Path(path).expanduser().absolute())
  # Use a clean environment for assignments; operator overrides are applied last.
  clean = {k: v for k, v in env.items() if k not in KNOWN}
  before = 'set -e\n_before=$(compgen -A variable)\nsource "$1" >&2\n'
  known_script = before
  known_script += 'for _key in $(compgen -A variable); do\n'
  known_script += 'case "$_key" in _*|BASH*|EUID|UID|PPID|SHELLOPTS|BASHPID|DIRSTACK|GROUPS|FUNCNAME|PIPESTATUS|OPTIND|OPTERR|SHELL|SHLVL|PWD|OLDPWD|IFS|RANDOM|SRANDOM|SECONDS|EPOCH*|LINENO|HISTCMD) continue;; esac\n'
  known_script += 'case "\n$_before\n" in *"\n$_key\n"*) continue;; esac\nprintf "%s\\0" "$_key"\ndone\nprintf "\\0"\n'
  names = sorted(KNOWN)
  for name in names:
    known_script += f'if declare -p {name} >/dev/null 2>&1; then printf "1\\0%s\\0" "${{#{name}[@]}}"; if (( ${{#{name}[@]}} )); then printf "%s\\0" "${{{name}[@]}}"; fi; else printf "0\\0"; fi\n'
  result = subprocess.run(['bash', '-c', known_script, 'config', str(path)],
                          env=clean, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
  require(result.returncode == 0, 'configuration evaluation failed (check Bash syntax)')
  fields = iter(result.stdout.decode().split('\0'))
  for name in fields:
    if not name:
      break
    require(name in KNOWN, f'unknown configuration setting: {name}')
  specified = set()
  values = dict(COMMON)
  values.update({'GKEYLL_CI_SETUP_' + k: v for k, v in SETUP.items()})
  for name in names:
    present = next(fields)
    entries = [next(fields) for _ in range(int(next(fields)))] if present == '1' else []
    if present == '1':
      specified.add(name)
      values[name] = entries if name.removeprefix('SLURM_CI_') in slurm_config.ARRAYS else (entries[0] if entries else '')
  file_values = dict(values)
  file_specified = set(specified)
  for name, value in env.items():
    if name.startswith(('GKEYLL_CI_SETUP_', 'SLURM_CI_', 'PERSONAL_', 'TEAM_WORKSTATION_')):
      require(name in KNOWN, f'unknown environment setting: {name}')
    if name in KNOWN:
      values[name] = value
  specified.update(set(env) & KNOWN)
  profile = None
  if mode == 'slurm':
    aliases = {'GKEYLL_CI_ROOT': 'ROOT', 'JAVA_HOME': 'JAVA_HOME', 'JENKINS_PORT': 'PORT', 'JENKINS_JOB': 'JOB_NAME', 'JENKINS_SESSION': 'SESSION'}
    overrides = {}
    for source, names in ((file_values, file_specified), (env, set(env))):
      for name in names:
        key = name.removeprefix('SLURM_CI_')
        if name.startswith('SLURM_CI_') and key in (*slurm_config.DEFAULTS, *slurm_config.ARRAYS):
          overrides[key] = source[name]
      for name, key in aliases.items():
        if name in names:
          overrides[key] = source[name]
    profile = slurm_config.load(values['GKEYLL_CI_CLUSTER'], environ=clean, overrides=overrides)
    slurm_config.validate_deployment(profile)
    for name, key in aliases.items():
      values[name] = profile[key]
    values['GKEYLL_CI_SLURM_OVERRIDES_FILE'] = str(Path(values['GKEYLL_CI_ROOT']) / 'setup/slurm-arrays.json')
    values.setdefault('SLURM_CI_NODE_LABEL', values['GKEYLL_CI_CLUSTER'])
    values.setdefault('SLURM_CI_GITHUB_CREDENTIAL_ID', 'gkeyll-github')
    for key, value in profile.items():
      if isinstance(value, str):
        values['SLURM_CI_' + key] = value
  values['JENKINS_JOB'] = values['JENKINS_JOB'] or {'personal': 'gkeyll-ci-personal', 'team': 'gkeyll-ci-team-workstation'}.get(mode, '')
  require(values['JENKINS_HOME'] and values['GKEYLL_CI_ROOT'], 'JENKINS_HOME and GKEYLL_CI_ROOT are required')
  for key in ('JENKINS_HOME', 'GKEYLL_CI_ROOT', 'JAVA_HOME'):
    require(Path(values[key]).is_absolute(), f'{key} must be absolute')
  port = values['JENKINS_PORT']
  require(port.isdigit() and 0 < int(port) < 65536, 'invalid Jenkins port')
  values['JENKINS_URL'] = values['JENKINS_URL'] or f'http://127.0.0.1:{port}'
  require(urllib.parse.urlsplit(values['JENKINS_URL']).hostname in ('127.0.0.1', 'localhost', '::1'), 'setup must use a loopback controller URL')
  url = urllib.parse.urlsplit(values['JENKINS_URL'])
  require(url.scheme in ('http', 'https') and not url.username and not url.password and not url.query and not url.fragment, 'invalid controller URL')
  values['CI_JENKINS_LOCAL_URL'] = values['CI_JENKINS_LOCAL_URL'] or values['JENKINS_URL']
  base = Path.home() / '.config/gkeyll/jenkins'
  for key, default in [('JENKINS_CLI_AUTH_FILE', str(base / f'{mode}.auth')), ('CI_JENKINS_READ_AUTH_FILE', str(Path(values['GKEYLL_CI_ROOT']) / 'jenkins-read.auth'))]:
    values[key] = values[key] or default
  for suffix, default in [('ADMIN_PASSWORD_FILE', base / f'{mode}.password'), ('WORK_DIR', Path(values['GKEYLL_CI_ROOT']).with_name(Path(values['GKEYLL_CI_ROOT']).name + '-workspace') if mode == 'team' else Path(values['GKEYLL_CI_ROOT']) / 'workspace'), ('TOOLCHAIN_PATH', env.get('PATH', ''))]:
    key = 'GKEYLL_CI_SETUP_' + suffix
    values[key] = values[key] or str(default)
  for suffix in ('EXECUTORS', 'SCAN_MINUTES', 'AGENT_PORT'):
    value = values['GKEYLL_CI_SETUP_' + suffix]
    require(value.isdigit() and int(value) > 0, f'{suffix} must be positive')
  require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._/-]*', values['GKEYLL_CI_TRUSTED_REF']) and '..' not in values['GKEYLL_CI_TRUSTED_REF'], 'invalid trusted revision')
  if not re.fullmatch(r'[0-9a-fA-F]{40}', values['GKEYLL_CI_TRUSTED_REF']):
    require(subprocess.run(['git', 'check-ref-format', 'refs/heads/' + values['GKEYLL_CI_TRUSTED_REF']], capture_output=True).returncode == 0, 'invalid trusted revision')
  app_id = values['GKEYLL_CI_SETUP_GITHUB_APP_ID']
  app_key = values['GKEYLL_CI_SETUP_GITHUB_APP_PRIVATE_KEY_FILE']
  require(bool(app_id) == bool(app_key), 'GitHub reporting requires both App ID and private-key file; omit both for local reporting')
  if app_id:
    require(re.fullmatch(r'[1-9][0-9]*', app_id), 'GitHub App ID must be positive')
    require(values['GKEYLL_CI_SETUP_GITHUB_APP_OWNER'] == 'gkeyllorg', 'GitHub App installation owner must be gkeyllorg')
  require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', values['GKEYLL_CI_RUNNER_ID']), 'GKEYLL_CI_RUNNER_ID must be a stable 1–64 character identifier')
  if mode == 'team':
    minutes = int(values['GKEYLL_CI_SETUP_SCAN_MINUTES'])
    require((minutes < 60 and 60 % minutes == 0) or
            (minutes % 60 == 0 and minutes <= 1440 and 1440 % minutes == 0),
            'SCAN_MINUTES must divide 60 below one hour, or be a whole number of hours dividing 24 (at most 1440 minutes)')
    for suffix in ('AGENT_HOST', 'AGENT_USER', 'AGENT_KEY_FILE', 'AGENT_HOST_KEY_FILE', 'AGENT_JAVA'):
      require(values['GKEYLL_CI_SETUP_' + suffix], f'{suffix} is required')
  prefix = 'PERSONAL_' if mode == 'personal' else 'TEAM_WORKSTATION_'
  if mode != 'slurm':
    for suffix in ('MKDEPS_SCRIPT', 'CONFIGURE_SCRIPT'):
      require(values.get(prefix + suffix), f'{prefix}{suffix} is required')
    values.setdefault(prefix + 'NODE_LABEL', mode)
    values.setdefault(prefix + 'GITHUB_CREDENTIAL_ID', 'gkeyll-github')
  credential_setting = {'personal': 'PERSONAL_', 'team': 'TEAM_WORKSTATION_', 'slurm': 'SLURM_CI_'}[mode] + 'GITHUB_CREDENTIAL_ID'
  if app_id:
    require(values[credential_setting].strip(), 'GitHub credential ID must not be empty when an App is configured')
  else:
    # Export an empty credential ID, even if an older credential remains stored.
    values[credential_setting] = ''
  return {'version': 1, 'mode': mode, 'config': str(path), 'values': values, 'profile': profile}


def validate_file_roles(config):
  v = config['values']
  outputs = [Path(v[name]).resolve() for name in ('JENKINS_CLI_AUTH_FILE', 'CI_JENKINS_READ_AUTH_FILE')]
  inputs = [Path(config['config']).resolve()] + [Path(v['GKEYLL_CI_SETUP_' + name]).resolve() for name in ('ADMIN_PASSWORD_FILE', 'GITHUB_APP_PRIVATE_KEY_FILE', 'AGENT_KEY_FILE', 'AGENT_PASSPHRASE_FILE', 'AGENT_HOST_KEY_FILE') if v['GKEYLL_CI_SETUP_' + name]]
  def folded(path):
    return unicodedata.normalize('NFC', str(path)).casefold()
  def same(a, b):
    return folded(a) == folded(b) or (a.exists() and b.exists() and os.path.samefile(a, b))
  require(not same(*outputs) and not any(same(a, b) for a in outputs for b in inputs),
          'authentication destinations must be distinct from each other and input files')
  home = Path(v['JENKINS_HOME']).resolve()
  reserved_dirs = [home / name for name in ('gkeyll-ci', 'init.groovy.d', 'jobs', 'nodes', 'plugins', 'secrets', 'users', 'war')]
  reserved_files = [home / 'config.xml', home / 'credentials.xml', selection(config['mode']).resolve(), Path(v['GKEYLL_CI_ROOT']).resolve() / 'jenkins.war']
  if config['mode'] == 'slurm':
    reserved_files.append(Path(v['GKEYLL_CI_SLURM_OVERRIDES_FILE']).resolve())
  if home.exists():
    reserved_files.extend(home.glob('*.xml'))
    # Check critical managed files without traversing plugin/build artifacts.
    for pattern in ('gkeyll-ci/*', 'init.groovy.d/*', 'secrets/*', 'users/*.xml', 'users/*/config.xml', 'nodes/*/config.xml'):
      reserved_files.extend(file for file in home.glob(pattern) if file.is_file())
    reserved_files.append(home / 'jobs' / v['JENKINS_JOB'] / 'config.xml')
  for path in outputs + inputs:
    canonical = Path(folded(path))
    require(not path.is_dir(), 'credential/configuration paths must be files')
    require(not any(canonical.is_relative_to(Path(folded(directory))) for directory in reserved_dirs)
            and not (path.parent == home and path.suffix.casefold() == '.xml')
            and not any(same(path, reserved) or Path(folded(reserved)).is_relative_to(canonical) for reserved in reserved_files),
            'credential/configuration path overlaps Jenkins or helper-managed files')


def validate_workspace(config):
  v = config['values']
  def canonical(path):
    return Path(unicodedata.normalize('NFC', str(Path(path).resolve())).casefold())
  home = canonical(v['JENKINS_HOME'])
  workspace = Path(v['GKEYLL_CI_SETUP_WORK_DIR'])
  if config['mode'] != 'team':
    workspace = workspace / v['JENKINS_JOB']
  workspace = canonical(workspace)
  protected_paths = [home / name for name in ('gkeyll-ci', 'init.groovy.d', 'jobs', 'nodes', 'plugins', 'secrets', 'users', 'war')]
  protected_paths.extend([home / 'config.xml', home / 'credentials.xml', canonical(selection(config['mode'])), canonical(config['config'])])
  protected_paths.extend(canonical(v[name]) for name in ('JENKINS_CLI_AUTH_FILE', 'CI_JENKINS_READ_AUTH_FILE'))
  protected_paths.extend(canonical(v['GKEYLL_CI_SETUP_' + name]) for name in ('ADMIN_PASSWORD_FILE', 'GITHUB_APP_PRIVATE_KEY_FILE', 'AGENT_KEY_FILE', 'AGENT_PASSPHRASE_FILE', 'AGENT_HOST_KEY_FILE') if v['GKEYLL_CI_SETUP_' + name])
  if Path(v['JENKINS_HOME']).exists():
    protected_paths.extend(canonical(path) for path in Path(v['JENKINS_HOME']).glob('*.xml'))
  require(not any(workspace.is_relative_to(path) or path.is_relative_to(workspace) for path in protected_paths)
          and not (workspace.parent == home and workspace.suffix == '.xml'),
          'workspace overlaps Jenkins-managed storage or protected configuration')


def client_environment(applied, environ):
  values = {k: str(v) for k, v in applied['values'].items() if isinstance(v, str)}
  if applied['mode'] == 'team':
    parent = values['JENKINS_JOB']
    values['JENKINS_ROOT_JOB'] = environ.get('JENKINS_ROOT_JOB', parent)
    values['JENKINS_JOB'] = values['JENKINS_ROOT_JOB'] + '/main'
  return {**values, **environ}


def validate_inputs(config):
  v = config['values']
  for key in ('JENKINS_URL', 'CI_JENKINS_LOCAL_URL'):
    address = urllib.parse.urlsplit(v[key])
    require(address.scheme in ('http', 'https') and not address.username and not address.password,
            f'{key} must be an HTTP(S) URL without embedded credentials')
  for key in ('JENKINS_HOME', 'GKEYLL_CI_ROOT', 'GKEYLL_CI_SETUP_WORK_DIR', 'JENKINS_CLI_AUTH_FILE', 'CI_JENKINS_READ_AUTH_FILE'):
    value = v[key]
    require(Path(value).is_absolute() and value != '/' and '..' not in Path(value).parts,
            f'{key} must be an absolute path other than root')
  validate_file_roles(config)
  if config['mode'] == 'team':
    require(not Path(v['GKEYLL_CI_SETUP_WORK_DIR']).resolve().is_relative_to(Path(v['GKEYLL_CI_ROOT']).resolve()), 'team working directory must be outside the CI root')
  for key in ('JENKINS_JOB', 'GKEYLL_CI_SETUP_ADMIN_USER', 'GKEYLL_CI_SETUP_NODE_NAME'):
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', v[key]), f'invalid {key}')
  require(v['GKEYLL_CI_SETUP_ADMIN_USER'].casefold() not in ('gkeyll-cache-reader', 'authenticated', 'anonymous', 'system', 'unknown'), 'administrator name is reserved')
  if config['mode'] == 'team':
    require(v.get('TEAM_WORKSTATION_GITHUB_CREDENTIAL_ID') != 'gkeyll-agent-ssh', 'GitHub credential ID is reserved for the SSH agent')
  validate_workspace(config)
  java = Path(v['JAVA_HOME']) / 'bin/java'
  require(java.is_file() and os.access(java, os.X_OK), 'JAVA_HOME must contain executable bin/java')
  version = subprocess.run([str(java), '-version'], capture_output=True, text=True, timeout=15)
  require(version.returncode == 0 and re.search(r'version "21[.\"]', version.stderr + version.stdout), 'Java 21 is required')
  for name, value in v.items():
    if name.endswith(('_BUILD_JOBS', '_REGRESSION_JOBS')):
      require(value.isdigit() and int(value) > 0, f'{name} must be positive')
    if name.endswith(('_MKDEPS_SCRIPT', '_CONFIGURE_SCRIPT')) and value:
      path = Path(value)
      require(not path.is_absolute() and '..' not in path.parts, f'{name} must be repository relative')
      path = HERE.parent.parent / path
      require(path.is_file(), f'missing {name}: {path}')
      require(subprocess.run(['bash', '-n', str(path)], capture_output=True).returncode == 0, f'invalid shell syntax: {name}')
  for suffix in ('ADMIN_PASSWORD_FILE', 'GITHUB_APP_PRIVATE_KEY_FILE', 'AGENT_KEY_FILE', 'AGENT_PASSPHRASE_FILE', 'AGENT_HOST_KEY_FILE'):
    value = v['GKEYLL_CI_SETUP_' + suffix]
    if value:
      require(Path(value).is_absolute(), f'{suffix} must be absolute')
      protected(value, missing=suffix == 'ADMIN_PASSWORD_FILE')
  require(v['GKEYLL_CI_SETUP_SERVICE_MANAGER'] in ('brew', 'systemd'), 'service manager must be brew or systemd')


def request(config, script):
  values = config['values']
  auth = protected(values['JENKINS_CLI_AUTH_FILE']).read_text().strip()
  req = urllib.request.Request(values['JENKINS_URL'].rstrip('/') + '/scriptText',
    data=urllib.parse.urlencode({'script': script}).encode(), headers={
      'Authorization': 'Basic ' + base64.b64encode(auth.encode()).decode()})
  try:
    with urllib.request.urlopen(req, timeout=120) as response:
      output = response.read().decode()
  except urllib.error.HTTPError as error:
    if error.code == 503:
      raise ControllerUnavailable('controller is still initializing; rerun setup when ready') from None
    raise RuntimeError('administrative request rejected; check authentication and controller configuration') from None
  except (urllib.error.URLError, TimeoutError):
    raise ControllerUnavailable('controller unavailable; start the configured service and rerun setup') from None
  # Jenkins can return HTTP 200 with a Groovy exception. Never print its body:
  # credential-provider exceptions can contain sensitive input.
  if not output.startswith('GKEYLL_RESULT='):
    raise RuntimeError('configurator failed; installation remains in maintenance state')
  return json.loads(output.split('\n', 1)[0].removeprefix('GKEYLL_RESULT='))


def invoke(config, operation, extra=None):
  payload = {**config, 'operation': operation, 'plugins': json.loads((HERE / 'jenkins-plugins.json').read_text())[config['mode']], **(extra or {})}
  payload['bootstrapScript'] = (HERE / 'jenkins_bootstrap.groovy').read_text()
  payload['artifacts'] = json.loads((HERE / 'jenkins-plugin-artifacts.json').read_text())
  if config['mode'] == 'team':
    payload['teamBootstrap'] = (HERE / 'team-bootstrap.groovy').read_text()
  encoded = base64.b64encode(json.dumps(payload).encode()).decode()
  chunks = json.dumps([encoded[i:i + 16000] for i in range(0, len(encoded), 16000)])
  return request(config, "def data = new groovy.json.JsonSlurper().parseText(new String(" + chunks + ".join('').decodeBase64(), 'UTF-8'))\n" + (HERE / 'jenkins_configure.groovy').read_text())


def service_command(values, action):
  manager = values['GKEYLL_CI_SETUP_SERVICE_MANAGER']
  name = shlex.quote(values['GKEYLL_CI_SETUP_SERVICE_NAME'])
  return f'brew services {action} {name}' if manager == 'brew' else f'sudo systemctl {action} {name}'


def main():
  os.umask(0o077)
  if len(sys.argv) >= 3 and sys.argv[2] == 'client':
    mode = sys.argv[1]
    arguments = sys.argv[3:]
    requested = None
    if '--config' in arguments:
      i = arguments.index('--config')
      require(i + 1 < len(arguments), '--config requires a file')
      requested = str(Path(arguments[i + 1]).expanduser().absolute())
      del arguments[i:i + 2]
    selected = selection(mode)
    if selected.exists():
      applied = json.loads(protected(selected).read_text())
      require(not requested or requested == applied['config'], 'selected configuration has not been applied')
      os.environ.update(client_environment(applied, dict(os.environ)))
    else:
      require(not requested, 'run setup with this configuration first')
    os.execv(str(HERE / 'gkeyll-ci.sh'), ['gkeyll-ci.sh', mode, *arguments])
  parser = argparse.ArgumentParser(description=__doc__, usage='gkeyll-ci.sh <platform> setup [--config FILE] [--dry-run | --check]')
  parser.add_argument('mode', choices=('personal', 'slurm', 'team'), help=argparse.SUPPRESS)
  parser.add_argument('command', choices=('setup', 'client'), help=argparse.SUPPRESS)
  parser.add_argument('--config')
  group = parser.add_mutually_exclusive_group()
  group.add_argument('--dry-run', action='store_true')
  group.add_argument('--check', action='store_true')
  args, remainder = parser.parse_known_args()
  selected = selection(args.mode)
  require(not remainder, 'unexpected setup arguments')
  path = args.config
  if not path and selected.exists():
    path = json.loads(protected(selected).read_text())['config']
  require(path, 'first setup requires --config')
  config = load_config(path, args.mode)
  validate_inputs(config)
  v = config['values']
  home = Path(v['JENKINS_HOME'])
  state_dir = home / 'gkeyll-ci'
  marker = state_dir / 'state.json'
  identity = [args.mode, v['GKEYLL_CI_CLUSTER'], str(home), v['GKEYLL_CI_ROOT'], v['JENKINS_JOB'], v['GKEYLL_CI_SETUP_ADMIN_USER'], v['GKEYLL_CI_SETUP_NODE_NAME']]
  if args.mode == 'team':
    identity.append(v['GKEYLL_CI_SETUP_WORK_DIR'])
  directory = home if home.exists() else home.parent
  while not directory.exists():
    directory = directory.parent
  require(directory.stat().st_uid == os.getuid() and not directory.stat().st_mode & 0o022,
          'Jenkins home/parent must be owned by the controller account and not writable by others')
  if marker.exists():
    state = json.loads(protected(marker).read_text())
    require(state['identity'] == identity, 'installation identity changed; use a fresh installation')
  else:
    require(not home.exists() or not any(home.iterdir()), 'refusing unmanaged/nonempty Jenkins home')
    if args.mode != 'team':
      ci_root = Path(v['GKEYLL_CI_ROOT'])
      allowed = {'jenkins.war'}
      if home.parent == ci_root:
        allowed.add(home.name)
      require(not ci_root.exists() or all(item.name in allowed for item in ci_root.iterdir()), 'fresh setup requires a new CI root')
    require(not Path(v['JENKINS_CLI_AUTH_FILE']).exists(), 'fresh setup requires a new CLI authentication-file location')
    state = {'id': str(uuid.uuid4()), 'identity': identity, 'phase': 'new'}
  config['id'] = state['id']
  if args.dry_run:
    public = {k: value for k, value in v.items() if k in (
      'JENKINS_HOME', 'JENKINS_URL', 'JENKINS_PORT', 'JENKINS_JOB',
      'GKEYLL_CI_ROOT', 'GKEYLL_CI_CLUSTER', 'GKEYLL_CI_RUNNER_ID', 'CI_JENKINS_LOCAL_URL',
      'GKEYLL_CI_SETUP_ADMIN_USER', 'GKEYLL_CI_SETUP_EXECUTORS',
      'GKEYLL_CI_SETUP_WORK_DIR', 'GKEYLL_CI_SETUP_NODE_NAME',
      'GKEYLL_CI_SETUP_AGENT_HOST', 'GKEYLL_CI_SETUP_AGENT_USER',
      'GKEYLL_CI_SETUP_SCAN_MINUTES') or k.endswith(('_NODE_LABEL', '_MKDEPS_SCRIPT', '_CONFIGURE_SCRIPT', '_BUILD_JOBS', '_REGRESSION_JOBS', '_GITHUB_CREDENTIAL_ID'))}
    previous = state_dir / 'applied.json'
    old = json.loads(previous.read_text())['values'] if previous.exists() else {}
    changes = {k: {'previous': old.get(k), 'desired': value} for k, value in public.items() if old.get(k) != value}
    print(json.dumps({'mode': args.mode, 'reporting': 'github' if v['GKEYLL_CI_SETUP_GITHUB_APP_ID'] else 'local', 'phase': state['phase'], 'settings': public,
      'changes': changes, 'plugins': json.loads((HERE / 'jenkins-plugins.json').read_text())[args.mode],
      'allocations': {lane: slurm_config.allocation(config['profile'], lane) for lane in slurm_config.LANES} if args.mode == 'slurm' else {},
      'action': 'validate, bootstrap, install plugins, configure, verify, enable'}, indent=2))
    return 0
  if args.check:
    require(marker.exists(), 'installation has not been prepared')
    result = invoke(config, 'inspect')
    print(json.dumps(result, indent=2))
    return 0 if result['ready'] else 1
  if state['phase'] not in ('new', 'preparing') and v['GKEYLL_CI_SETUP_GITHUB_APP_PRIVATE_KEY_FILE']:
    protected(v['GKEYLL_CI_SETUP_GITHUB_APP_PRIVATE_KEY_FILE'])
  if state['phase'] == 'new':
    # Publish ownership and progress together; never leave an unmarked partial home.
    home.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=home.parent, prefix='.gkeyll-prepare-') as temporary:
      staging = Path(temporary) / 'home'
      state['phase'] = 'preparing'
      save(staging / 'gkeyll-ci/state.json', state)
      if home.exists():
        home.rmdir()  # Only the previously validated empty home may be replaced.
      os.rename(staging, home)
  protected(state_dir)
  with (state_dir / 'lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = json.loads(protected(marker).read_text())
    require(state['identity'] == identity, 'installation identity changed')
    if state['phase'] == 'preparing':
      for key, prompt in [('ADMIN_PASSWORD_FILE', 'Initial Jenkins administrator password: ')]:
        file = protected(v['GKEYLL_CI_SETUP_' + key], missing=True)
        if not file.exists():
          require(sys.stdin.isatty(), f'provide protected {key} for noninteractive setup')
          secret = getpass.getpass(prompt)
          require(secret, 'empty secret')
          write_private(file, secret + '\n')
      if not Path(v['JENKINS_CLI_AUTH_FILE']).exists():
        token = '11' + secrets.token_hex(16)
        write_private(v['JENKINS_CLI_AUTH_FILE'], v['GKEYLL_CI_SETUP_ADMIN_USER'] + ':' + token + '\n')
      save(state_dir / 'bootstrap.json', {'user': v['GKEYLL_CI_SETUP_ADMIN_USER'], 'password': str(protected(v['GKEYLL_CI_SETUP_ADMIN_PASSWORD_FILE'])), 'auth': v['JENKINS_CLI_AUTH_FILE']})
      write_private(home / 'config.xml', '<hudson><numExecutors>0</numExecutors><useSecurity>true</useSecurity><authorizationStrategy class="hudson.security.FullControlOnceLoggedInAuthorizationStrategy"><denyAnonymousReadAccess>true</denyAnonymousReadAccess></authorizationStrategy><securityRealm class="hudson.security.HudsonPrivateSecurityRealm"><disableSignup>true</disableSignup></securityRealm><slaveAgentPort>-1</slaveAgentPort></hudson>')
      write_private(home / 'init.groovy.d/01-gkeyll.groovy', (HERE / 'jenkins_bootstrap.groovy').read_text())
      if not (state_dir / 'cache.auth').exists():
        write_private(state_dir / 'cache.auth', 'gkeyll-cache-reader:11' + secrets.token_hex(16) + '\n')
      state['phase'] = 'prepared'
      save(marker, state)
    resuming_update = (state_dir / 'setup-in-progress').exists()
    if state['phase'] == 'prepared' or resuming_update:
      print('Start the configured Jenkins service, then rerun setup.')
      print(service_command(v, 'start'))
      if args.mode == 'slurm':
        launch_env = {**os.environ, **{k: val for k, val in v.items() if isinstance(val, str)}}
        launch_env.pop('GKEYLL_CI_SLURM_OVERRIDES_FILE', None)
        subprocess.run([str(HERE / 'jenkins-slurm_cluster.sh'), v['GKEYLL_CI_CLUSTER'], 'start'], env=launch_env, check=True)
      # A running controller authenticates successfully only after bootstrap.
    try:
      result = invoke(config, 'inspect')
    except ControllerUnavailable:
      if state['phase'] == 'prepared' or resuming_update:
        return 3
      raise
    require(result['id'] == state['id'], 'controller identity mismatch')
    result = invoke(config, 'apply')
    print(json.dumps(result, indent=2))
    if result.get('busy'):
      return 4
    if result.get('restart'):
      if args.mode == 'slurm':
        print('Stop the idle controller: tmux send-keys -t ' + shlex.quote(v['JENKINS_SESSION']) + ' C-c')
        print('Then rerun setup with the same configuration to start and resume.')
      elif not result.get('agentReconnect'):
        print(service_command(v, 'restart'))
        print('Then rerun setup with the same configuration.')
      return 3
    if not result['ready']:
      raise RuntimeError('configuration incomplete; rerun after correcting reported differences')
    save(selected, config)
    state['phase'] = 'ready'
    save(marker, state)
    return 0


if __name__ == '__main__':
  try:
    sys.exit(main())
  except RuntimeError as error:
    print(f'ERROR: {error}', file=sys.stderr)
    sys.exit(1)
  except (ValueError, OSError, subprocess.SubprocessError) as error:
    print(f'ERROR: {error}', file=sys.stderr)
    sys.exit(2)
