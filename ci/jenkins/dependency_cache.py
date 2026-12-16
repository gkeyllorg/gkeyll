#!/usr/bin/env python3
"""Build and reuse reviewed dependency installations for Jenkins."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from prebuilt_config import GROUPS, evaluate_config, macho_runtime_valid, replace_file, write_config


BUILD_FILES = ('install-deps/mkdeps.sh', 'install-deps/build-cudss.sh',
               'install-deps/build-eirene.sh', 'install-deps/build-luajit.sh',
               'install-deps/build-openblas.sh', 'install-deps/build-openmpi.sh',
               'install-deps/build-parmetis.sh', 'install-deps/build-superlu.sh',
               'install-deps/build-superlu_dist.sh', 'install-deps/build-tcc.sh',
               'configure', 'Makefile')


def cache_version():
    # Mach-O relocation changes only macOS snapshots; retain Linux cache keys.
    return 4 if sys.platform == 'darwin' else 3


def fingerprint(source, scripts, platform, trusted_scripts=(), trusted_root=None):
    h = hashlib.sha256(f'dependency-cache-v{cache_version()}\0'.encode() + platform.encode())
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
    """Record installed content, including link targets, for cache validation."""
    result = {}
    for path in sorted(p for root in ('gkylsoft', 'dependencies')
                       for p in (entry / root).rglob('*')):
        relative = path.relative_to(entry).as_posix()
        if path.is_symlink():
            result[relative] = ['link', os.readlink(path)]
        elif path.is_file():
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(chunk)
            result[relative] = ['file', h.hexdigest()]
    return result


def valid(entry, key):
    try:
        data = json.loads((entry / 'manifest.json').read_text())
        config = entry / 'config.mak'
        targets = entry / 'alltargets.mak'
        if (data != {'version': cache_version(), 'key': key,
                     'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
                     'alltargets_sha256': hashlib.sha256(targets.read_bytes()).hexdigest(),
                     'installed_files': installed_files(entry)}
                or not (entry / 'gkylsoft').is_dir()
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
        if args.command == 'publish' and not valid(entry, key):
            if not args.prefix:
                p.error('publish requires --prefix')
            if entry.is_symlink() or entry.is_file():
                entry.unlink()
            elif entry.exists():
                shutil.rmtree(entry)
            entry.mkdir()
            (entry / 'gkylsoft').mkdir()
            try:
                write_config(source / 'config.mak', entry / 'gkylsoft',
                             entry / 'dependencies', entry / 'config.mak')
                shutil.copyfile(source / 'alltargets.mak', entry / 'alltargets.mak')
                (entry / 'manifest.json').write_text(json.dumps({
                    'version': cache_version(), 'key': key,
                    'config_sha256': hashlib.sha256((entry / 'config.mak').read_bytes()).hexdigest(),
                    'alltargets_sha256': hashlib.sha256((entry / 'alltargets.mak').read_bytes()).hexdigest(),
                    'installed_files': installed_files(entry)}))
                args.report.write_text(f'status=built\nkey={key}\n')
            except Exception:
                shutil.rmtree(entry)
                raise
        if not valid(entry, key):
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
