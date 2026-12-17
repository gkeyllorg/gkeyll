#!/usr/bin/env python3
"""Build and reuse reviewed dependency installations for Jenkins."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

from prebuilt_config import GROUPS, evaluate_config, macho_runtime_valid, replace_file, write_config


BUILD_FILES = ('install-deps/mkdeps.sh', 'install-deps/build-cudss.sh',
               'install-deps/build-eirene.sh', 'install-deps/build-luajit.sh',
               'install-deps/build-openblas.sh', 'install-deps/build-openmpi.sh',
               'install-deps/build-parmetis.sh', 'install-deps/build-superlu.sh',
               'install-deps/build-superlu_dist.sh', 'install-deps/build-tcc.sh',
               'configure', 'Makefile')


CACHE_VERSION = 1  # Bump when existing dependency snapshots cannot be reused.


def fingerprint(source, scripts, platform, trusted_scripts=(), trusted_root=None):
    h = hashlib.sha256(f'gkeyll-dependencies-v{CACHE_VERSION}\0{sys.platform}\0{platform}'.encode())
    for name in (*BUILD_FILES, *scripts):
        path = source / name
        h.update(name.encode() + b'\0' + path.read_bytes())
    for name in trusted_scripts:
        if trusted_root is None:
            raise ValueError('Trusted Slurm scripts require a trusted source root')
        path = trusted_root / name
        h.update(name.encode() + b'\0' + path.read_bytes())
    for name in ('CC', 'CXX', 'FC', 'MPICC', 'MPICXX', 'ARCH_FLAGS', 'CUDA_HOME', 'PERSONAL_MPI_HOME',
                 'CRAY_MPICH_DIR', 'NCCL_DIR', 'NVHPC_ROOT', 'LOADEDMODULES',
                 'MODULEPATH', 'GKEYLL_CI_DEPENDENCY_EPOCH'):
        h.update(name.encode() + b'=' + os.environ.get(name, '').encode() + b'\0')
    return h.hexdigest()


def installed_files(entry):
    """Record directories, file contents and execute permissions, and symlink targets."""
    result = {}
    roots = (entry / 'gkylsoft', entry / 'dependencies')
    for root in roots:
        if not stat.S_ISDIR(root.lstat().st_mode):
            raise ValueError(f'Expected a cache directory: {root}')
    pending = list(roots)
    while pending:
        path = pending.pop()
        relative = path.relative_to(entry).as_posix()
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            result[relative] = ['link', os.readlink(path)]
        elif stat.S_ISDIR(mode):
            result[relative] = ['dir']
            # An empty directory must also be usable by the private restore.
            # iterdir propagates enumeration errors that pathlib globbing skips.
            if not os.access(path, os.X_OK):
                raise PermissionError(f'Cannot search cached directory: {path}')
            pending.extend(path.iterdir())
        elif stat.S_ISREG(mode):
            h = hashlib.sha256()
            with path.open('rb') as stream:
                execute_bits = os.fstat(stream.fileno()).st_mode & 0o111
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(chunk)
            result[relative] = ['file', h.hexdigest(), execute_bits]
        else:
            raise ValueError(f'Unexpected file type in dependency cache: {path}')
    return result


def remove_entry(entry):
    """Remove an invalid cache entry under the publication lock."""
    if entry.is_symlink() or not entry.is_dir():
        entry.unlink(missing_ok=True)
        return
    try:
        shutil.rmtree(entry)
    except PermissionError:
        # Restore directory access before retrying. Files need no mode change
        # to unlink, and links can point outside this cache entry.
        pending = [entry]
        while pending:
            directory = pending.pop()
            mode = directory.lstat().st_mode
            if stat.S_ISDIR(mode):
                if mode & stat.S_IRWXU != stat.S_IRWXU:
                    directory.chmod(stat.S_IMODE(mode) | stat.S_IRWXU)
                with os.scandir(directory) as children:
                    pending.extend(Path(child.path) for child in children
                                   if child.is_dir(follow_symlinks=False))
        shutil.rmtree(entry)


def valid(entry, key):
    try:
        data = json.loads((entry / 'manifest.json').read_text())
        config = entry / 'config.mak'
        targets = entry / 'alltargets.mak'
        if (data != {'version': CACHE_VERSION, 'key': key,
                     'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
                     'alltargets_sha256': hashlib.sha256(targets.read_bytes()).hexdigest(),
                     'installed_files': installed_files(entry)}
                or not macho_runtime_valid(entry / 'dependencies')):
            return False
        values = evaluate_config(config)
        if Path(values['PREFIX']) != entry / 'gkylsoft':
            return False
        for flag, paths in GROUPS:
            if flag and values[flag] != '1':
                continue
            if paths[0] == 'LAPACK_INC_DIR' and (values['USE_LAPACK_LITE'] == '1' or sys.platform == 'darwin'):
                continue
            if any(values[name] and not Path(values[name]).is_dir() for name in paths):
                return False
        return True
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError):
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=('publish', 'use'))
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--platform', required=True)
    p.add_argument('--mkdeps', required=True)
    p.add_argument('--configure', required=True)
    p.add_argument('--environment-script', default='')
    p.add_argument('--profile-script', default='')
    p.add_argument('--driver-script', default='')
    p.add_argument('--trusted-root', type=Path)
    p.add_argument('--prefix', type=Path)
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    source = args.source.resolve()
    scripts = tuple(x for x in (args.mkdeps, args.configure, args.environment_script) if x)
    trusted_scripts = tuple(x for x in (args.profile_script, args.driver_script) if x)
    key = fingerprint(source, scripts, args.platform, trusted_scripts,
                      args.trusted_root.resolve() if args.trusted_root else None)
    root = args.root.resolve() / args.platform
    entry = root / key
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        usable = valid(entry, key)
        if args.command == 'publish' and not usable:
            if not args.prefix:
                p.error('publish requires --prefix')
            remove_entry(entry)
            entry.mkdir()
            (entry / 'gkylsoft').mkdir()
            try:
                write_config(source / 'config.mak', entry / 'gkylsoft',
                             entry / 'dependencies', entry / 'config.mak')
                shutil.copyfile(source / 'alltargets.mak', entry / 'alltargets.mak')
                (entry / 'manifest.json').write_text(json.dumps({
                    'version': CACHE_VERSION, 'key': key,
                    'config_sha256': hashlib.sha256((entry / 'config.mak').read_bytes()).hexdigest(),
                    'alltargets_sha256': hashlib.sha256((entry / 'alltargets.mak').read_bytes()).hexdigest(),
                    'installed_files': installed_files(entry)}))
                args.report.write_text(f'status=built\nkey={key}\n')
            except Exception:
                remove_entry(entry)
                raise
            usable = valid(entry, key)
        if not usable:
            args.report.write_text(f'status=miss\nkey={key}\n')
            return 3
        if args.command == 'use' and args.prefix:
            prefix = args.prefix.resolve()
            destination = prefix.parent / 'dependencies'
            environment = write_config(entry / 'config.mak', prefix, destination, source / 'config.mak')
            replace_file(source / 'alltargets.mak', (entry / 'alltargets.mak').read_bytes())
            if not valid(entry, key):
                raise RuntimeError('Dependency cache changed while creating the private build snapshot')
            if b'--build-adas=yes' in (source / args.mkdeps).read_bytes():
                subprocess.run([sys.executable, str(Path(__file__).with_name('adas_cache.py')),
                                '--source', str(source),
                                '--root', os.environ['GKEYLL_CI_ADAS_CACHE_ROOT'],
                                '--prefix', str(prefix),
                                '--report', os.environ['GKEYLL_CI_ADAS_REPORT']], check=True)
            replace_file(source / 'ci-dependency-env.txt', ''.join(
                f'{name}={value}\n' for name, value in environment.items()).encode())
        state = ('built' if args.report.is_file() and
                 'status=built' in args.report.read_text() else 'hit')
        args.report.write_text(f'status={state}\nkey={key}\n')
        print(f'Dependency cache: {state} ({key[:12]})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
