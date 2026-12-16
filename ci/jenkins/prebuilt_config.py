#!/usr/bin/env python3
"""Copy configured dependencies into one CI run and write its build config."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

GROUPS = (
    ('', ('LAPACK_INC_DIR', 'LAPACK_LIB_DIR')),
    ('', ('SUPERLU_INC_DIR', 'SUPERLU_LIB_DIR')),
    ('USE_MPI', ('CONF_MPI_INC_DIR', 'CONF_MPI_LIB_DIR')),
    ('USE_LUA', ('CONF_LUA_INC_DIR', 'CONF_LUA_LIB_DIR')),
    ('USE_NCCL', ('CONF_NCCL_INC_DIR', 'CONF_NCCL_LIB_DIR')),
    ('USE_CUDSS', ('CONF_CUDSS_INC_DIR', 'CONF_CUDSS_LIB_DIR')),
)
VARIABLES = ('PREFIX', 'BUILD_APP', 'CC', 'USE_LAPACK_LITE', 'CUDAMATH_LIB_DIR') + tuple(dict.fromkeys(
    name for flag, paths in GROUPS for name in (flag, *paths) if name))


def replace_file(path, content):
    """Atomically replace a generated file without following its old symlink."""
    descriptor, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def evaluate_config(source):
    """Let Make evaluate expressions; do not approximate its assignment syntax."""
    with tempfile.TemporaryDirectory(prefix='gkeyll-config-values-') as directory:
        root = Path(directory)
        makefile = root / 'probe.mk'
        escaped = str(source).replace(' ', '\\ ').replace('#', '\\#')
        marker = '__GKEYLL_CI_VALUE__'
        makefile.write_text('include ' + escaped + '\n'
                           + ''.join('$(info ' + marker + name + '=$(' + name + '))\n'
                                     for name in VARIABLES)
                           + '.PHONY: ci-values\nci-values:\n\t@:\n')
        environment = dict(os.environ, MAKEFLAGS='')
        environment.pop('PREFIX', None)
        environment.pop('INSTALL_PREFIX', None)
        result = subprocess.run(['make', '-s', '-f', str(makefile), 'ci-values'],
                                check=True, env=environment, capture_output=True, text=True)
        values = dict(line[len(marker):].split('=', 1) for line in result.stdout.splitlines()
                      if line.startswith(marker) and '=' in line[len(marker):])
        if set(values) != set(VARIABLES):
            raise ValueError('Could not evaluate all prebuilt config variables')
        return {name: values[name].strip() for name in VARIABLES}


def system_path(path):
    # OS libraries and platform SDKs remain part of the machine's toolchain.
    return any(path == root or root in path.parents for root in
               map(Path, ('/usr', '/lib', '/lib64', '/System')))


def dependency_root(path):
    for index in range(len(path.parts) - 1, 0, -1):
        if path.parts[index] in ('include', 'lib', 'lib64', 'bin'):
            return Path(*path.parts[:index])
    return path


def remap(path, mappings):
    for old, new in sorted(mappings.items(), key=lambda pair: len(pair[0]), reverse=True):
        if path == old or path.startswith(old + '/'):
            return new + path[len(old):]
    return path


MACHO_MAGIC = {bytes.fromhex(value) for value in (
    'feedface', 'cefaedfe', 'feedfacf', 'cffaedfe',
    'cafebabe', 'bebafeca', 'cafebabf', 'bfbafeca')}


def macho_files(root):
    """Yield copied Mach-O images, excluding static archives and source files."""
    for path in root.rglob('*'):
        if path.is_file() and not path.is_symlink():
            with path.open('rb') as stream:
                if stream.read(4) in MACHO_MAGIC:
                    yield path


def macho_load_commands(path):
    libraries = subprocess.run(['otool', '-L', str(path)], check=True,
                               capture_output=True, text=True).stdout
    references = list(dict.fromkeys(
        line.strip().split(' (', 1)[0] for line in libraries.splitlines()[1:]
        if ' (compatibility version ' in line))
    identity = subprocess.run(['otool', '-D', str(path)], capture_output=True,
                              text=True)
    header = re.compile(r'^' + re.escape(str(path)) + r'(?: \(architecture [^)]+\))?:$')
    ids = [line.strip() for line in identity.stdout.splitlines()[1:]
           if line.strip() and not header.fullmatch(line.strip())]
    if len(set(ids)) > 1:
        raise ValueError(f'Universal Mach-O library has differing install names: {path}: {ids}')
    library_id = ids[0] if identity.returncode == 0 and ids else ''
    commands = subprocess.run(['otool', '-l', str(path)], check=True,
                              capture_output=True, text=True).stdout
    rpaths = list(dict.fromkeys(re.findall(
        r'(?m)^\s*cmd LC_RPATH\s*\n\s*cmdsize \d+\s*\n\s*path (.*?) \(offset \d+\)', commands)))
    return references, library_id, rpaths


def relocate_macho(stage, destination, mappings):
    """Give copied macOS libraries load commands independent of their build tree."""
    if sys.platform != 'darwin':
        return
    for image in macho_files(stage):
        references, library_id, rpaths = macho_load_commands(image)
        final_image = destination / image.relative_to(stage)
        changes = []
        if library_id and remap(library_id, mappings) != library_id:
            changes.extend(('-id', '@rpath/' + Path(library_id).name))
        for reference in references:
            if reference == library_id:
                continue
            target = remap(reference, mappings)
            if target != reference:
                target_path = Path(target)
                if not (stage / target_path.relative_to(destination)).is_file():
                    raise ValueError(f'Missing copied Mach-O dependency: {reference} ({image})')
                relative = os.path.relpath(target_path, final_image.parent)
                changes.extend(('-change', reference, '@loader_path/' + relative))
        for rpath in rpaths:
            target = remap(rpath, mappings)
            if target != rpath:
                relative = os.path.relpath(target, final_image.parent)
                changes.extend(('-rpath', rpath, '@loader_path/' + relative))
        if changes:
            subprocess.run(['install_name_tool', *changes, str(image)], check=True)
        references, library_id, rpaths = macho_load_commands(image)
        if any(remap(path, mappings) != path for path in (*references, library_id, *rpaths)):
            raise ValueError(f'Mach-O image still references its source tree: {image}')


def macho_runtime_valid(root):
    """Reject a cache whose copied images require removed install paths."""
    if sys.platform != 'darwin':
        return True
    manifest = json.loads((root / 'manifest.json').read_text())
    mappings = manifest['mappings']
    for image in macho_files(root):
        references, library_id, rpaths = macho_load_commands(image)
        for path in (*references, library_id, *rpaths):
            if remap(path, mappings) != path:
                return False
            # Shared-cache dylibs need not appear as ordinary files. /usr/local
            # is not part of that cache and must still be checked.
            shared_cache = any(path == directory or path.startswith(directory + '/')
                               for directory in ('/usr/lib', '/System/Library'))
            if path.startswith('/') and not shared_cache and not Path(path).exists():
                return False
    return True


def prepare_dependencies(source, destination, mpiexec):
    source_text = source.read_text()
    path_names = set(re.findall(r'(?m)^([A-Z][A-Z0-9_]*(?:_INC_DIR|_LIB_DIR))\s*[:?+]?=', source_text))
    unsupported = sorted(path_names - set(VARIABLES) - {'FIN_APP_LIB_DIR'})
    if unsupported:
        raise ValueError('Unsupported dependency paths in config.mak: ' + ', '.join(unsupported)
                         + '; update the CI dependency snapshot helper before reusing this build')
    if not re.search(r'(?m)^(?:override\s+)?PREFIX\s*[:?]?=', source_text):
        raise ValueError('Prebuilt config.mak must define PREFIX')
    digest = hashlib.sha256(source_text.encode()).hexdigest()
    manifest_file = destination / 'manifest.json'
    if manifest_file.is_file():
        manifest = json.loads(manifest_file.read_text())
        if manifest['source_sha256'] != digest:
            raise ValueError('Prebuilt config changed during this run; start a new CI run')
        if 'adas_dir' not in manifest:
            raise ValueError('Dependency snapshot predates ADAS copying; start a new CI run')
        return manifest
    if destination.exists():
        raise ValueError(f'Incomplete dependency copy already exists: {destination}')
    values = evaluate_config(source)
    original_prefix = Path(values['PREFIX'])
    if original_prefix == Path('/') or not original_prefix.is_absolute() or not original_prefix.is_dir():
        raise ValueError(f'Prebuilt PREFIX is not an absolute directory: {original_prefix}')
    adas_source = original_prefix / 'gkeyll/share/adas'
    if values['BUILD_APP'] in ('gyrokinetic', 'pkpm') and not any(
            path.is_file() for path in adas_source.glob('*.npy')):
        raise ValueError(f'Missing ADAS .npy data in {adas_source}; '
                         'prepare the prebuilt dependencies with --build-adas=yes')
    paths = {}
    for flag, names in GROUPS:
        if flag and values[flag] != '1':
            continue
        # The Darwin Makefile links Accelerate and overrides these config paths.
        if names[0] == 'LAPACK_INC_DIR' and (values['USE_LAPACK_LITE'] == '1' or sys.platform == 'darwin'):
            continue
        paths.update((name, values[name]) for name in names if values[name])
    if values['CC'] == 'nvcc' and values['CUDAMATH_LIB_DIR']:
        paths['CUDAMATH_LIB_DIR'] = values['CUDAMATH_LIB_DIR']
    roots = set()
    if not system_path(original_prefix):
        # Preserve newly installed libraries even before they have a dedicated
        # path group in this helper. Exclude Gkeyll outputs below.
        roots.add(original_prefix)
    previous_snapshot = source.parent / 'dependencies/gkylsoft'
    if previous_snapshot.is_dir():
        # A published CI cache has already relocated its libraries once.
        # Include that complete prefix when copying it into another build.
        roots.add(previous_snapshot)
    for name, value in paths.items():
        path = Path(value)
        if not path.is_absolute() or not path.is_dir():
            raise ValueError(f'{name} is not an absolute dependency directory: {value}')
        if not system_path(path):
            roots.add(dependency_root(path))
    if mpiexec and Path(mpiexec).is_absolute() and not system_path(Path(mpiexec)):
        if not Path(mpiexec).is_file():
            raise ValueError(f'MPI launcher does not exist: {mpiexec}')
        roots.add(dependency_root(Path(mpiexec)))

    mappings = {} if system_path(original_prefix) else {
        str(original_prefix): str(destination / 'gkylsoft')}
    copied = {}
    canonical_copies = {}
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.dependencies-', dir=destination.parent))
    try:
        for root in sorted(roots, key=lambda path: (len(path.parts), str(path))):
            if any(parent == root or parent in root.parents for parent in copied):
                continue
            canonical = root.resolve()
            if canonical in canonical_copies:
                mappings[str(root)] = str(canonical_copies[canonical])
                continue
            if destination == canonical or canonical in destination.parents:
                raise ValueError(f'Dependency destination is inside its source: {root}')
            if original_prefix == root or original_prefix in root.parents:
                relative = Path('gkylsoft') / root.relative_to(original_prefix)
            else:
                key = hashlib.sha256(str(root).encode()).hexdigest()[:12]
                relative = Path('external') / key / root.name
            target = destination / relative
            # Dereference links so neither versioned install aliases nor library
            # symlinks retain references to the machine owner's installation.
            def ignore(directory, names):
                if Path(directory) == original_prefix:
                    return {'gkeyll', 'gkeyll-results'} & set(names)
                return set()
            shutil.copytree(root, stage / relative, symlinks=False, ignore=ignore)
            copied[root] = target
            canonical_copies[canonical] = target
            mappings[str(root)] = str(target)
            mappings[str(canonical)] = str(target)
        # ADAS is a runtime dependency inside the otherwise excluded Gkeyll
        # installation. Snapshot it separately, including for system prefixes.
        adas_dir = ''
        if adas_source.is_dir():
            relative = Path('data/adas')
            shutil.copytree(adas_source, stage / relative, symlinks=False)
            adas_dir = str(destination / relative)
        relocate_macho(stage, destination, mappings)
        paths = {name: remap(value.rstrip('/'), mappings) for name, value in paths.items()}
        libdirs = list(dict.fromkeys(value for name, value in paths.items() if 'LIB_DIR' in name))
        mpi_home = ''
        if 'CONF_MPI_LIB_DIR' in paths:
            mpi_home = str(dependency_root(Path(paths['CONF_MPI_LIB_DIR'])))
            if not mpiexec and (Path(mpi_home) / 'bin/mpiexec').is_file():
                mpiexec = str(Path(mpi_home) / 'bin/mpiexec')
            elif not mpiexec:
                mpiexec = str(dependency_root(Path(values['CONF_MPI_LIB_DIR'])) / 'bin/mpiexec')
        manifest = dict(source_config=str(source), source_sha256=digest,
                        mappings=mappings, paths=paths, library_dirs=libdirs,
                        mpi_home=mpi_home, mpiexec=remap(mpiexec, mappings),
                        adas_dir=adas_dir)
        (stage / 'source-config.mak').write_text(source_text)
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        environment = runtime_environment(manifest, destination)
        exports = ''.join(
            'export ' + key + '=' + shlex.quote(value) + '\n'
            for key, value in environment.items() if value and key != 'LD_LIBRARY_PATH')
        exports += ('export LD_LIBRARY_PATH=' + shlex.quote(':'.join(libdirs))
                    + '${LD_LIBRARY_PATH:+:"$LD_LIBRARY_PATH"}\n')
        (stage / 'env.sh').write_text(exports)
        stage.rename(destination)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def runtime_environment(manifest, destination):
    previous = (remap(path, manifest['mappings'])
                for path in os.environ.get('LD_LIBRARY_PATH', '').split(':') if path)
    libdirs = list(dict.fromkeys([*manifest['library_dirs'], *previous]))
    return dict(LD_LIBRARY_PATH=':'.join(libdirs), MPI_HOME=manifest['mpi_home'],
                OPAL_PREFIX=manifest['mpi_home'], MPIEXEC=manifest['mpiexec'],
                GKEYLL_CI_DEPENDENCY_ENV=str(destination / 'env.sh'))


def write_config(source, prefix, destination, output, mpiexec=''):
    manifest = prepare_dependencies(source, destination, mpiexec)
    if manifest['adas_dir']:
        # Each build owns its share directory: Make installs revision-specific
        # radiation fits here, so do not link it to the shared dependency copy.
        shutil.copytree(manifest['adas_dir'], prefix / 'gkeyll/share/adas',
                        symlinks=False, dirs_exist_ok=True)
    config = (destination / 'source-config.mak').read_text()
    config = re.sub(r'(?m)^(override\s+)?PREFIX(?=\s*[:?]?=)',
                    lambda match: (match[1] or '') + 'GKEYLL_CI_DEPENDENCY_PREFIX', config)
    config = config.replace('$(PREFIX)', '$(GKEYLL_CI_DEPENDENCY_PREFIX)')
    config = config.replace('${PREFIX}', '${GKEYLL_CI_DEPENDENCY_PREFIX}')
    alternatives = '|'.join(re.escape(old) for old in
                            sorted(manifest['mappings'], key=len, reverse=True))
    if alternatives:
        config = re.sub('(' + alternatives + r')(?=/|[\s\'"#;)]|$)',
                        lambda match: manifest['mappings'][match[1]], config)
    config += '\n# Private dependency snapshot for this CI run\n'
    for name, value in manifest['paths'].items():
        config += f'override {name} := {value}\n'
    # Keep the literal assignment for historical regression-tool readers.
    config += (f'\n# Jenkins run installation\nPREFIX={prefix}\n'
               f'override PREFIX := {prefix}\noverride INSTALL_PREFIX := {prefix}\n')
    # Legacy configs can pin GKYL_SHARE_DIR to the original installation.
    # Generic dependency remapping points that at an excluded gkeyll tree;
    # compile against this build's data copy and revision-specific fits instead.
    config += f'override GKYL_SHARE_DIR := {prefix}/gkeyll/share\n'
    replace_file(output, config.encode())
    return runtime_environment(manifest, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--prefix', type=Path, required=True)
    parser.add_argument('--dependencies', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('config.mak'))
    parser.add_argument('--mpiexec', default='')
    parser.add_argument('--format', choices=('json', 'env'), default='json',
                        help='Runtime environment output (env uses literal KEY=value lines)')
    args = parser.parse_args()
    for path in (args.config, args.prefix, args.dependencies):
        if not path.is_absolute():
            parser.error(f'Expected an absolute path: {path}')
    try:
        result = write_config(args.config, args.prefix, args.dependencies, args.output, args.mpiexec)
        if args.format == 'env':
            # Jenkins can read these using sandbox-approved string operations.
            # Reject line breaks so one value cannot turn into multiple entries.
            if any('\n' in value or '\r' in value for value in result.values()):
                raise ValueError('Runtime environment values must not contain line breaks')
            output = '\n'.join(f'{key}={value}' for key, value in result.items())
        else:
            output = json.dumps(result)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'prebuilt-config: {error}\n')
    print(output)


if __name__ == '__main__':
    main()
