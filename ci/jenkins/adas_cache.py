#!/usr/bin/env python3
"""Install a complete, versioned ADAS snapshot for Jenkins builds."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import tempfile
import urllib.error


FILES = ('install-deps/mkdeps.sh', 'install-deps/download-adas.sh',
         'gyrokinetic/data/adas/download_adas.py',
         'gyrokinetic/data/adas/process_adas.py')
TOTAL_DOWNLOAD_TIMEOUT = 600


@contextmanager
def download_deadline(seconds):
    """Bound a complete download, including a server that sends bytes slowly."""
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def expired(_signum, _frame):
        raise TimeoutError('OpenADAS download exceeded the overall time limit')

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)


def digest(source):
    h = hashlib.sha256(b'adas-cache-v1\0')
    for name in FILES:
        h.update(name.encode() + b'\0' + (source / name).read_bytes())
    return h.hexdigest()


def expected(source):
    namespace = runpy.run_path(str(source / 'gyrokinetic/data/adas/process_adas.py'))
    tables = {f'{table}_{element.lower()}.npy'
              for element in namespace['ADAS_FILES']
              for table in ('ioniz', 'recomb', 'logT', 'logN')}
    raw = {name for props in namespace['ADAS_FILES'].values()
           for table, name in props.items() if table != 'zmax'}
    return sorted(tables | raw)


def valid(path, key, names):
    try:
        manifest = json.loads((path / 'manifest.json').read_text())
        return (manifest.get('version') == 1 and manifest.get('key') == key
                and set(manifest.get('files', {})) == set(names)
                and all((path / name).is_file() and (path / name).stat().st_size > 0
                        and hashlib.sha256((path / name).read_bytes()).hexdigest() == manifest['files'][name]
                        for name in names))
    except (OSError, ValueError):
        return False


def unavailable(error):
    if isinstance(error, urllib.error.HTTPError):
        return 500 <= error.code < 600
    return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError))


def main():
    p = argparse.ArgumentParser()
    for name in ('source', 'root', 'prefix', 'report'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    source, root = args.source.resolve(), args.root.resolve()
    key = digest(source)
    names = expected(source)
    entry = root / key
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = valid(entry, key, names)
        refresh = os.environ.get('GKEYLL_CI_ADAS_REFRESH', '').lower() == 'true'
        state = 'hit'
        if not cached or refresh:
            state = 'downloaded'
            with tempfile.TemporaryDirectory(prefix='.adas-', dir=root) as temporary:
                stage = Path(temporary)
                old = Path.cwd()
                downloaded = True
                try:
                    os.chdir(stage)
                    with download_deadline(TOTAL_DOWNLOAD_TIMEOUT):
                        runpy.run_path(str(source / 'gyrokinetic/data/adas/process_adas.py'), run_name='__main__')
                except Exception as error:
                    if unavailable(error) and cached:
                        state = 'unavailable'
                        downloaded = False
                    else:
                        state = 'unavailable' if unavailable(error) else 'error'
                        args.report.write_text(f'status={state}\nkey={key}\nused_cache=false\nerror={str(error).replace(chr(10), " ")}\n')
                        raise RuntimeError('OpenADAS unavailable' if state == 'unavailable' else 'ADAS data download failed') from error
                finally:
                    os.chdir(old)
                if downloaded:
                    if not all((stage / name).is_file() and (stage / name).stat().st_size > 0 for name in names):
                        raise RuntimeError('ADAS download produced incomplete tables')
                    checksums = {name: hashlib.sha256((stage / name).read_bytes()).hexdigest()
                                 for name in names}
                    (stage / 'manifest.json').write_text(json.dumps({'version': 1, 'key': key, 'files': checksums}))
                    if entry.is_symlink() or entry.is_file():
                        entry.unlink()
                    elif entry.exists():
                        shutil.rmtree(entry)
                    shutil.copytree(stage, entry)
        target = args.prefix / 'gkeyll/share/adas'
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            if name.endswith('.npy'):
                shutil.copy2(entry / name, target / name)
                shutil.copy2(entry / name, source / 'gyrokinetic/data/adas' / name)
        args.report.write_text(f'status={state}\nkey={key}\nused_cache={str(state in ("hit", "unavailable")).lower()}\n')
        print(f'ADAS cache: {state} ({key[:12]})')


if __name__ == '__main__':
    main()
