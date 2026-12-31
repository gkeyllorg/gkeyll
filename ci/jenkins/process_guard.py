#!/usr/bin/env python3
"""Run one CI command, terminate its remaining descendants, and reap children."""
import argparse
import ctypes
import errno
import math
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import time


class SupervisorError(RuntimeError):
  """Infrastructure or cleanup failed, independently of the command's status."""


def supervise(command, timeout=0, expected_parent=None):
  parent = os.getppid()
  if parent <= 1 or expected_parent is not None and parent != expected_parent:
    raise SupervisorError('caller exited before supervisor startup')
  linux = sys.platform.startswith('linux')
  if linux:
    # Orphaned grandchildren belong to this supervisor, rather than PID 1.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
      raise OSError(ctypes.get_errno(), 'cannot enable child subreaper')
  requested = []
  signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
  previous = {sig: signal.signal(sig, lambda number, frame: requested.append(number)) for sig in signals}
  try:
    depth = max(0, int(os.environ.get('GKYL_PROCESS_GUARD_DEPTH', '0')))
  except ValueError:
    depth = 0
  # Inner supervisors must finish escalation before an outer one kills them.
  grace = 2.0 / (depth + 1)
  process = None
  cookie = os.environ.get('GKYL_PROCESS_GUARD_COOKIE', '') + ':' + secrets.token_hex(16)
  cookie_pattern = re.compile(r'(?:^| )GKYL_PROCESS_GUARD_COOKIE=' + re.escape(cookie) + r'(?=[:\s]|$)')

  def children():
    if linux:
      return [int(pid) for pid in Path(f'/proc/self/task/{os.getpid()}/children').read_text().split()]
    if sys.platform == 'darwin':
      # macOS cannot adopt grandchildren. A private inherited cookie identifies
      # this command's descendants even after they change groups or sessions.
      # Keep the environment snapshot in memory; never log it (it has secrets).
      output = subprocess.check_output(['/bin/ps', 'eww', '-U', str(os.getuid()),
        '-o', 'pid=,command='], text=True, errors='replace', stderr=subprocess.PIPE)
      return [int(row.split(None, 1)[0]) for row in output.splitlines()
        if cookie_pattern.search(row)]
    return []

  def send_group(sig):
    try:
      os.killpg(process.pid, sig)
    except (ProcessLookupError, PermissionError):
      # Darwin can report EPERM for a group containing only an unreaped zombie.
      # remaining() reaps and retries; persistent denial becomes cleanup failure.
      pass

  def remaining(sig):
    process.poll()  # Reap the Popen child before checking adopted children.
    active = process.returncode is None
    for pid in children():
      if pid == process.pid:
        continue
      try:
        reaped = os.waitpid(pid, os.WNOHANG)[0] if linux else 0
        if not reaped:
          os.kill(pid, sig)
          active = True
      except (ProcessLookupError, ChildProcessError):
        pass
      except PermissionError:
        active = True
    try:
      os.killpg(process.pid, 0)
      active = True
    except ProcessLookupError:
      pass
    except PermissionError:
      # The leader may have become a zombie since poll(); reap on the next pass.
      active = True
    return active

  try:
    children()  # Refuse to start work if descendant inspection is unavailable.
    if requested or os.getppid() != parent:
      raise SupervisorError('caller exited before command launch')
    process = subprocess.Popen(command, start_new_session=True,
      env={**os.environ, 'GKYL_PROCESS_GUARD_DEPTH': str(depth + 1),
        'GKYL_PROCESS_GUARD_COOKIE': cookie})
    deadline = time.monotonic() + timeout if timeout else None
    result = None
    try:
      while process.poll() is None:
        if linux:
          # Reap exited orphans continuously, without stopping live MPI helpers.
          for pid in children():
            if pid != process.pid:
              try:
                os.waitpid(pid, os.WNOHANG)
              except ChildProcessError:
                pass
        if requested or os.getppid() != parent:
          result = 128 + (requested[0] if requested else signal.SIGTERM)
          break
        if deadline is not None and time.monotonic() >= deadline:
          result = 124
          break
        time.sleep(0.05)
      if result is None:
        result = process.returncode
        if result < 0:
          result = 128 - result
    finally:
      # Also clean descendants after success: the leader can exit while helpers
      # or MPI daemons are still running. Never signal by executable/user name.
      send_group(signal.SIGTERM)
      try:
        deadline = time.monotonic() + grace
        while remaining(signal.SIGTERM) and time.monotonic() < deadline:
          time.sleep(0.05)
      finally:
        send_group(signal.SIGKILL)
      deadline = time.monotonic() + 2
      while remaining(signal.SIGKILL) and time.monotonic() < deadline:
        time.sleep(0.05)
      if remaining(signal.SIGKILL):
        raise SupervisorError('CI descendants remain after forced cleanup')
    if requested or os.getppid() != parent:
      result = 128 + (requested[0] if requested else signal.SIGTERM)
    return result
  finally:
    try:
      if process is not None and process.poll() is None:
        process.kill()
        process.wait(timeout=2)
    finally:
      for sig, handler in previous.items():
        signal.signal(sig, handler)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--timeout', type=float, default=0)
  parser.add_argument('--exit-marker', action='store_true')
  parser.add_argument('--expected-parent', type=int)
  parser.add_argument('command', nargs=argparse.REMAINDER)
  args = parser.parse_args()
  command = args.command[1:] if args.command[:1] == ['--'] else args.command
  if not command or not math.isfinite(args.timeout) or args.timeout < 0:
    parser.error('provide a command and a nonnegative timeout')
  status = 'ok'
  try:
    result = supervise(command, args.timeout, expected_parent=args.expected_parent)
  except (OSError, subprocess.SubprocessError, SupervisorError) as error:
    status = 'error'
    print(f'ERROR: process supervisor: {error}', file=sys.stderr)
    result = 127 if getattr(error, 'errno', None) == errno.ENOENT else 125
  if args.exit_marker:
    print(f'__SUPERVISOR_STATUS__:{status}', flush=True)
    print(f'__EXIT__:{result}', flush=True)
  return result


if __name__ == '__main__':
  sys.exit(main())
