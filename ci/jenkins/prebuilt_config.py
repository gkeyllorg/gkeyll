#!/usr/bin/env python3
"""Copy configured dependencies into one CI run and write its build config."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import stat
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple

if sys.platform == 'darwin':
    import ctypes

    # Darwin realpath(3) returns the filesystem spelling, including the name
    # used to reach a hard link. pathlib resolves symlinks but keeps input case.
    _realpath = ctypes.CDLL(None, use_errno=True).realpath
    _realpath.argtypes = (ctypes.c_char_p, ctypes.c_char_p)
    _realpath.restype = ctypes.c_void_p
    _path_max = os.pathconf('/', 'PC_PATH_MAX')


def physical_path(path):
    """Resolve an existing path for use as a snapshot key."""
    if sys.platform != 'darwin':
        return path.resolve(strict=True)
    result = ctypes.create_string_buffer(_path_max)
    if not _realpath(os.fsencode(path), result):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(path))
    return Path(os.fsdecode(result.value))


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


def same_entry(left, right):
    """Distinguish two spellings of one directory entry from separate hard links."""
    if left == right:
        return True
    try:
        info = left.lstat()
        if not os.path.samestat(info, right.lstat()) or not left.parent.samefile(right.parent):
            return False
    except FileNotFoundError:
        return False
    if left.name == right.name or stat.S_ISDIR(info.st_mode) or info.st_nlink == 1:
        return True
    return not {left.name, right.name}.issubset(os.listdir(left.parent))


def dependency_root(path):
    directories = ('include', 'lib', 'lib64', 'bin')
    for index in range(len(path.parts) - 1, 0, -1):
        name = path.parts[index]
        if name in directories:
            return Path(*path.parts[:index])
        if name.lower() in directories:
            component = Path(*path.parts[:index + 1])
            if same_entry(component, component.with_name(name.lower())):
                return component.parent
    return path


def remap(path, mappings):
    """Use the most specific mapped path component."""
    parent = path
    while parent:
        if parent in mappings:
            return mappings[parent] + path[len(parent):]
        parent = parent.rpartition('/')[0]
    return path


MACHO_MAGIC = {bytes.fromhex(value) for value in (
    'feedface', 'cefaedfe', 'feedfacf', 'cffaedfe',
    'cafebabe', 'bebafeca', 'cafebabf', 'bfbafeca')}


def is_macho(path):
    with path.open('rb') as stream:
        return stream.read(4) in MACHO_MAGIC


def macos_shared_cache(path):
    return any(path == directory or path.startswith(directory + '/')
               for directory in ('/usr/lib', '/System/Library'))


def macho_files(root):
    """Yield copied Mach-O images, excluding static archives and source files."""
    for path in root.rglob('*'):
        if not path.is_symlink() and path.is_file() and is_macho(path):
            yield path


class MachOSlice(NamedTuple):
    references: dict
    library_id: str
    rpaths: list
    executable: bool


def macho_load_commands(path):
    commands = subprocess.run(['otool', '-arch', 'all', '-hv', '-l', str(path)], check=True,
                              capture_output=True, text=True).stdout
    # otool labels each architecture of a universal image. Thin images have no label.
    sections = re.split(r'(?m)^.* \(architecture ([^()\s]+)\):$', commands)
    slices = {}
    architectures = zip(sections[1::2], sections[2::2]) if len(sections) > 1 else [('', commands)]
    for arch, section in architectures:
        header = re.search(r'(?m)^MH_\S+\s+(\S+)\s+(\S+)\s+\S+\s+(\S+)', section)
        if not header or header[3] not in ('EXECUTE', 'DYLIB', 'BUNDLE', 'DYLINKER', 'DYLIB_STUB'):
            continue  # A fat static archive also has the universal Mach-O magic.
        if not arch:
            arch = header[1].lower()
            if arch == 'x86_64' and header[2] in ('Haswell', 'H'):
                arch = 'x86_64h'
            elif arch == 'arm64' and header[2] == 'E':
                arch = 'arm64e'
        required = {}
        library_id = ''
        rpaths = []
        for command, value in re.findall(
                r'(?m)^\s*cmd (LC_\w+)\s*\n\s*cmdsize \d+\s*\n\s*(?:name|path) (.*?) \(offset \d+\)', section):
            if command == 'LC_ID_DYLIB':
                library_id = value
            elif command == 'LC_RPATH':
                rpaths.append(value)
            elif command in ('LC_LOAD_DYLIB', 'LC_LOAD_WEAK_DYLIB', 'LC_REEXPORT_DYLIB',
                             'LC_LOAD_UPWARD_DYLIB', 'LC_LAZY_LOAD_DYLIB'):
                required[value] = required.get(value, False) or command != 'LC_LOAD_WEAK_DYLIB'
        slices[arch] = MachOSlice(required, library_id, rpaths, header[3] == 'EXECUTE')
    return slices


def edit_macho(image, edits):
    """Apply common edits once. Split universal images only for architecture-specific edits."""
    mode = stat.S_IMODE(image.stat().st_mode)
    if not mode & stat.S_IWUSR:
        image.chmod(mode | stat.S_IWUSR)
    try:
        common = next(iter(edits.values()))
        if all(changes == common for changes in edits.values()):
            for command in common:
                subprocess.run(['install_name_tool', *command, str(image)], check=True)
        else:
            with tempfile.TemporaryDirectory(dir=image.parent) as directory:
                slices = []
                for arch, changes in edits.items():
                    thin = Path(directory) / arch
                    subprocess.run(['lipo', str(image), '-thin', arch, '-output', thin], check=True)
                    for command in changes:
                        subprocess.run(['install_name_tool', *command, thin], check=True)
                    slices.append(thin)
                rebuilt = Path(directory) / 'universal'
                subprocess.run(['lipo', '-create', *slices, '-output', rebuilt], check=True)
                shutil.copyfile(rebuilt, image)
    finally:
        if not mode & stat.S_IWUSR:
            image.chmod(mode)


def macho_source_path(value, loader_dir, executable_dir=None):
    """Expand a dyld path in the context of the image that supplied it."""
    token, _, suffix = value.partition('/')
    if token == '@loader_path':
        source = loader_dir / suffix
    elif token == '@executable_path' and executable_dir is not None:
        source = executable_dir / suffix
    elif os.path.isabs(value):
        source = Path(value)
    else:
        return None
    # Resolve ".." in the source layout. Keep the final symlink's install name.
    if '..' in source.parts:
        source = source.resolve() if source.name == '..' else source.parent.resolve() / source.name
    return source


def copied_macho_target(source, mappings):
    if source is None:
        return None
    mapped = remap(str(source), mappings)
    if mapped != str(source):
        return Path(mapped)
    try:
        canonical = physical_path(source)
    except OSError:
        canonical = source.resolve()  # Retain lexical remapping for unavailable optional loads.
    mapped = remap(str(canonical), mappings)
    if mapped != str(canonical):
        return Path(mapped)
    return None


def relocate_rpaths(rpaths, source_dir, executable_dir, mappings, stage, destination, final_dir):
    """Keep the first occurrence of each relocated runpath in dyld search order."""
    if len(set(rpaths)) != len(rpaths):
        raise ValueError(f'Duplicate LC_RPATH in source image under {source_dir}: {rpaths}')
    desired = []
    for path in rpaths:
        source = macho_source_path(path, source_dir, executable_dir)
        target = copied_macho_target(source, mappings)
        if source is not None and target is None:
            # Only individual files may have been selected from this directory.
            canonical = source.resolve()
            relative = external_location(canonical)
            if (stage / relative).is_dir():
                target = destination / relative
        new = '@loader_path/' + os.path.relpath(target, final_dir) if target is not None else path
        desired.append(new)

    replacements = [(old, new) for old, new in zip(rpaths, desired) if old != new]
    ordered = list(dict.fromkeys(desired))
    if len(ordered) != len(desired) or any(new in rpaths for _, new in replacements):
        # install_name_tool disallows replacing a path and deleting its new name
        # in one invocation. Reinstall the ordered list only for colliding edits.
        remove = [arg for old in rpaths for arg in ('-delete_rpath', old)]
        add = [arg for new in ordered for arg in ('-add_rpath', new)]
        return remove, add
    return [], [arg for old, new in replacements for arg in ('-rpath', old, new)]


def install_name_aliases(image, library_name, directories):
    """Expose a dylib's installed name beside each convenience link used by clients."""
    if Path(library_name).parent != Path('@rpath'):
        return
    for directory in directories:
        alias = directory / Path(library_name).name
        if not os.path.lexists(alias):
            alias.symlink_to(os.path.relpath(image, directory))
        elif not alias.samefile(image):
            raise ValueError(f'Conflicting dylib install name: {alias} ({image})')


class MachOLoads(NamedTuple):
    source: Path
    original: MachOSlice
    relocated: MachOSlice
    renamed: dict


def macho_search_dirs(rpaths, loader_dir, executable_dir, inherited):
    local = (macho_source_path(path, loader_dir, executable_dir) for path in rpaths)
    paths = dict.fromkeys(path for path in local if path is not None)
    paths.update(dict.fromkeys(inherited))
    return tuple(paths)


def verify_macho_loads(images, stage, destination, mappings):
    """Follow each copied load chain with its own executable and inherited runpaths."""
    external_files = {}
    architectures = {}
    for image, arch in images:
        source = images[image, arch].source
        for path in (image, source):
            architectures.setdefault(path, set()).add(arch)

    def slice_for(path, arch):
        available = architectures.get(path, ())
        if arch in available:
            return arch
        fallback = {'arm64e': 'arm64', 'x86_64h': 'x86_64'}.get(arch)
        return fallback if fallback in available else None

    def resolve_load(name, loader, executable, search, arch):
        if name.startswith('@rpath/'):
            candidates = (directory / name[len('@rpath/'):] for directory in search)
        else:
            candidates = (macho_source_path(name, loader, executable),)
        for path in candidates:
            if path is not None and path.is_file():
                physical = physical_path(path)
                if macos_shared_cache(str(physical)):
                    return path
                if physical not in architectures:
                    # A host-installed library can also inherit the executable's
                    # runpaths. Inspect only libraries reached by the load chain.
                    slices = macho_load_commands(physical) if is_macho(physical) else {}
                    architectures[physical] = set(slices)
                    for cpu, commands in slices.items():
                        images[physical, cpu] = MachOLoads(physical, commands, commands, {})
                if slice_for(physical, arch):
                    return path
        return None

    # Also check library-local runpaths when no bundled executable loads the
    # library. Unknown client paths stay unresolved until an executable supplies them.
    pending = []
    for (image, arch), loads in images.items():
        exe_dirs = (loads.source.parent, image.parent) if loads.original.executable else (None, None)
        pending.append((image, arch, exe_dirs, (), (), frozenset()))
    visited = set()
    while pending:
        image, arch, exe_dirs, old_dirs, new_dirs, ancestors = pending.pop()
        loads = images[image, slice_for(image, arch)]
        old_dirs = macho_search_dirs(loads.original.rpaths, loads.source.parent, exe_dirs[0], old_dirs)
        new_dirs = macho_search_dirs(loads.relocated.rpaths, image.parent, exe_dirs[1], new_dirs)
        context = (image, arch, exe_dirs, old_dirs, new_dirs)
        if context in visited:
            continue
        visited.add(context)
        ancestors = ancestors | {image}
        for name, required in loads.original.references.items():
            old = resolve_load(name, loads.source.parent, exe_dirs[0], old_dirs, arch)
            if old is None and required:
                continue  # The host or its OS shared cache can supply this load.
            new = resolve_load(loads.renamed.get(name, name), image.parent, exe_dirs[1], new_dirs, arch)
            if old is None and new is None:
                continue  # An absent weak dependency remains absent.
            target = copied_macho_target(old, mappings)
            expected = stage / target.relative_to(destination) if target is not None else old
            if new is None or expected is None or not expected.is_file() or not expected.samefile(new):
                raise ValueError(f'Incomplete copied Mach-O runpath or dependency: {image.name} '
                                 f'loads {name} from {old}, snapshot resolves to {new}')
            child = physical_path(new)
            if target is None:
                # Keep the lookup name (including version symlinks) and the slice
                # actually used. OS shared-cache loads have no on-disk slice to record.
                used = external_files.setdefault(str(old), set())
                selected = slice_for(child, arch)
                if selected:
                    used.add(selected)
            if child not in ancestors and (child, slice_for(child, arch)) in images:
                pending.append((child, arch, exe_dirs, old_dirs, new_dirs, ancestors))
    return {path: sorted(external_files[path]) for path in sorted(external_files)}


def relocate_macho(stage, destination, mappings, alias_dirs, locations):
    """Give copied macOS libraries load commands independent of their build tree."""
    if sys.platform != 'darwin':
        return {}
    origins = {str(target): str(source) for source, target in locations.items()}
    images = {}
    for image in macho_files(stage):
        source = Path(remap(str(image), origins))
        source_dir = source.parent
        final_dir = destination / image.parent.relative_to(stage)

        slices = macho_load_commands(image)
        edits = {}
        renamed = {}
        for arch, commands in slices.items():
            references, library_id, rpaths, executable = commands
            executable_dir = source_dir if executable else None
            renamed[arch] = {}
            changes = []
            library_name = library_id
            if os.path.isabs(library_id) and copied_macho_target(Path(library_id), mappings) is not None:
                runtime_name = Path(library_id).name
                sibling = image.with_name(runtime_name)
                if not sibling.is_file() or not sibling.samefile(image):
                    runtime_name = image.name
                library_name = '@rpath/' + runtime_name
                changes.extend(('-id', library_name))
            install_name_aliases(image, library_name, alias_dirs.get(image, ()))
            for path, required in references.items():
                target = copied_macho_target(macho_source_path(path, source_dir, executable_dir), mappings)
                if target is None:
                    continue
                if required and not (stage / target.relative_to(destination)).is_file():
                    raise ValueError(f'Missing copied Mach-O dependency: {path} ({image})')
                relative = '@loader_path/' + os.path.relpath(target, final_dir)
                if relative != path:
                    changes.extend(('-change', path, relative))
                    renamed[arch][path] = relative
            remove, runpaths = relocate_rpaths(rpaths, source_dir, executable_dir, mappings, stage,
                                               destination, final_dir)
            changes.extend(runpaths)
            edits[arch] = [command for command in (remove, changes) if command]
        original = slices
        if any(edits.values()):
            edit_macho(image, edits)
            slices = macho_load_commands(image)
        for arch, commands in slices.items():
            paths = (*commands.references, commands.library_id, *commands.rpaths)
            if any(remap(path, mappings) != path for path in paths):
                raise ValueError(f'Mach-O image still references its source tree: {image}')
            images[image, arch] = MachOLoads(source, original[arch], commands, renamed[arch])
    return verify_macho_loads(images, stage, destination, mappings)


def unavailable_external_library(manifest):
    """Return the first host library missing its install name or a previously used slice."""
    if sys.platform != 'darwin':
        return None
    required = manifest.get('external_runtime_files', {})
    if isinstance(required, list):
        # Older private snapshots recorded lookup paths only.
        required = dict.fromkeys(required, ())
    available = {}
    for name, slices in required.items():
        path = Path(name)
        if not path.is_file():
            return path
        if slices:
            physical = path.resolve()
            if physical not in available:
                available[physical] = set(macho_load_commands(physical)) if is_macho(physical) else set()
            if not available[physical].issuperset(slices):
                return path
    return None


def macho_runtime_valid(root):
    """Reject a cache whose copied images require removed install paths."""
    if sys.platform != 'darwin':
        return True
    manifest = json.loads((root / 'manifest.json').read_text())
    mappings = manifest['mappings']
    if unavailable_external_library(manifest) is not None:
        return False
    for image in macho_files(root):
        for references, library_id, rpaths, _ in macho_load_commands(image).values():
            if len(set(rpaths)) != len(rpaths):
                return False
            for path in (*references, library_id, *rpaths):
                if remap(path, mappings) != path:
                    return False
            required_paths = [name for name, required in references.items() if required]
            for path in (*required_paths, library_id, *rpaths):
                if references.get(path) and path.startswith('@loader_path/'):
                    if not (image.parent / path[len('@loader_path/'):]).is_file():
                        return False
                # Shared-cache dylibs need not appear as ordinary files. /usr/local
                # is not part of that cache and must still be checked.
                if path.startswith('/') and not macos_shared_cache(path) and not Path(path).exists():
                    return False
    return True


def snapshot_path(path, locations, excluded):
    """Find the destination of a canonical source path under a copied root."""
    for parent in (path, *path.parents):
        if parent in locations:
            return locations[parent] / path.relative_to(parent)
        if parent in excluded:
            break
    return None


def launcher_contents(target):
    """Identify launcher formats independently of the name used to reach the file."""
    with target.open('rb') as stream:
        header = stream.read(32)
    magic = header[:4]
    if magic.startswith(b'#!'):
        return True
    if magic == b'\x7fELF':
        kind = subprocess.check_output(['file', '-b', '--mime-type', str(target)], text=True).strip()
        if kind in ('application/x-executable', 'application/x-pie-executable'):
            return True
        # Older position-independent executables can lack DF_1_PIE. Only inspect
        # ambiguous shared objects with a nonzero ELF32/ELF64 entry point.
        if kind != 'application/x-sharedlib' or len(header) < 32:
            return False
        entry_size = {1: 4, 2: 8}.get(header[4], 0)
        if not any(header[24:24 + entry_size]):
            return False
        headers = subprocess.check_output(['objdump', '-p', str(target)],
                                          env=dict(os.environ, LC_ALL='C'))
        # A named shared library (e.g. libc) can itself have an interpreter.
        return bool(re.search(rb'^\s*INTERP\s+off\s', headers, re.M)
                    and not re.search(rb'^\s*SONAME\s+', headers, re.M))
    if sys.platform == 'darwin' and magic in MACHO_MAGIC:
        return any(commands.executable for commands in macho_load_commands(target).values())
    return False


def external_targets(roots, excluded, stage):
    """Return external paths to install and launcher aliases to recreate in the mirror."""
    visited = set()
    targets = set()
    launcher_dirs = set()
    inspected = {}

    def is_launcher(target, alias):
        info = target.stat()
        if not stat.S_ISREG(info.st_mode):
            return False
        if '.py' in (target.suffix, alias.suffix):
            return True
        identity = (info.st_dev, info.st_ino)
        if identity not in inspected:
            inspected[identity] = launcher_contents(target)
        return inspected[identity]

    def visit(directory, root):
        if directory in visited:
            return
        visited.add(directory)
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                if path in excluded:
                    continue
                if entry.is_symlink():
                    target = physical_path(path)
                    # Keep intermediate install names even when only a leaf file
                    # from the external directory is selected for the snapshot.
                    link = path
                    while link.is_symlink():
                        hop = link.parent / os.readlink(link)
                        link = physical_path(hop.parent) / hop.name
                        if link.is_symlink() and snapshot_path(link, roots, excluded) is None:
                            targets.add(link)
                    if snapshot_path(target, roots, excluded) is None:
                        if target == stage or target in stage.parents:
                            raise ValueError(f'Dependency destination is inside its source: {target}')
                        if is_launcher(target, path):
                            launcher_dir, package_dir = target.parent, path.parent
                            # Match known package names even when pkg/bin/tool points
                            # into vendor/libexec. Vendor-only names are scanned later.
                            launcher_dirs.add((launcher_dir, package_dir))
                            while package_dir != root and launcher_dir != launcher_dir.parent:
                                package_dir, launcher_dir = package_dir.parent, launcher_dir.parent
                                launcher_dirs.add((launcher_dir, package_dir))
                        targets.add(target)
                        if target.is_dir():
                            visit(target, target)
                elif entry.is_dir():
                    visit(path, root)

    for root in roots:
        visit(root, root)
    # Preserve resource aliases without pulling unrelated vendor trees into the copy.
    resource_links = {}
    waiting = {}  # Resolved destination -> aliases waiting for it to be selected.
    mirrored_dirs = set()
    probed = set()

    def resource_destination(link):
        try:
            physical = physical_path(link)
        except (OSError, RuntimeError):
            return None  # An unrelated broken or cyclic link isn't a resource.
        return None if physical in excluded else physical

    while launcher_dirs:
        directory, names_dir = launcher_dirs.pop()
        if directory in visited or (directory, names_dir) in probed:
            continue
        probed.add((directory, names_dir))
        with os.scandir(names_dir) as entries:
            for entry in entries:
                sibling = directory / entry.name
                try:
                    info = sibling.lstat()
                except (FileNotFoundError, NotADirectoryError, PermissionError):
                    continue  # Only the matching name in the vendor tree is optional.
                physical = sibling
                if stat.S_ISLNK(info.st_mode):
                    physical = resource_destination(sibling)
                    if physical is None:
                        continue
                    if physical in targets or physical in visited or physical.parent in visited:
                        targets.add(sibling)
                        continue
                    waiting.setdefault(physical, set()).add(sibling)
                    info = physical.stat()
                elif sys.platform == 'darwin':
                    # The name came from the package, whose spelling may differ.
                    physical = sibling = physical_path(sibling)
                if entry.is_dir() and stat.S_ISDIR(info.st_mode):
                    package_child = physical_path(Path(entry.path))
                    if package_child in visited:
                        # Probe the resolved pair once, including for directory aliases
                        # that point back to an ancestor. Mirror only selected children.
                        launcher_dirs.add((physical, package_child))
                        if physical != sibling:
                            resource_links[sibling] = physical
                            mirrored_dirs.add(physical)
                elif stat.S_ISREG(info.st_mode) and info.st_nlink > 1 and entry.is_file():
                    # Selected launchers need their own paths to find adjacent resources.
                    if sibling in targets:
                        continue
                    package_file = physical_path(Path(entry.path))
                    selected = package_file.parent in visited or package_file in targets
                    if selected and package_file not in excluded and os.path.samestat(info, entry.stat()):
                        if is_launcher(physical, sibling):
                            # Helpers can resolve their own filename to find adjacent data.
                            targets.update((sibling, physical))
                        else:
                            # Other vendor symlinks can lead to this same hard link.
                            resource_links[physical] = package_file
    if probed:
        # A newly retained alias also contributes its parent to the sparse mirror.
        # Notify aliases waiting on each path, including those waiting on a directory.
        work = list(targets | resource_links.keys() | mirrored_dirs)
        represented = set()
        scan_dirs = {directory for directory, _ in probed} | {path.parent for path in work}
        scanned = set()

        def retain(alias, physical):
            resource_links[alias] = physical
            work.append(alias)
            if physical in mirrored_dirs and physical not in scan_dirs:
                # A directory reached by a retained alias can itself supply aliases.
                scan_dirs.add(physical)
                work.append(physical)

        while work:
            path = work.pop()
            if path not in represented:
                represented.add(path)
                mirrored_dirs.add(path.parent)
                work.append(path.parent)
                for alias in waiting.pop(path, ()):
                    retain(alias, path)

            # Package names guided the initial walk. A contributing vendor directory
            # can also have its own names for selected resources. Inspect only symlinks.
            if path not in scan_dirs or path in visited or path in scanned:
                continue
            scanned.add(path)
            try:
                entries = os.scandir(path)
            except PermissionError:
                continue  # A known resource may be accessible in a search-only directory.
            with entries:
                for entry in entries:
                    if not entry.is_symlink():
                        continue
                    alias = Path(entry.path)
                    physical = resource_destination(alias)
                    if physical is None:
                        continue
                    if physical in represented or physical in visited or physical.parent in visited:
                        retain(alias, physical)
                    else:
                        waiting.setdefault(physical, set()).add(alias)
    resource_links = {path: target for path, target in resource_links.items() if path not in targets}
    targets.update(resource_links)
    return sorted(targets, key=lambda path: (len(path.parts), path)), resource_links


class Snapshot:
    """Create entries in a fresh staging tree using the destination's name semantics."""
    def __init__(self, stage):
        self.directories = {stage}
        self.link_sources = {}
        self.alias_dirs = {}

    def mkdir(self, directory):
        if directory not in self.directories:
            self.mkdir(directory.parent)
            # An existing entry under a different spelling cannot be merged.
            directory.mkdir()
            self.directories.add(directory)

    def link(self, source, target, installed):
        relative = os.path.relpath(installed, target.parent)
        try:
            target.symlink_to(relative)
        except FileExistsError:
            # Discovery can reach one intermediate link through two spellings.
            previous = self.link_sources.get(target.lstat().st_ino)
            if previous is None or not same_entry(source, previous) or os.readlink(target) != relative:
                raise
        else:
            self.link_sources[target.lstat().st_ino] = source
        if source.is_file() and installed.parent != target.parent:
            self.alias_dirs.setdefault(installed, set()).add(target.parent)


def copy_dependency(source, target, locations=None, excluded=(), snapshot=None):
    """Copy a tree with writable directories. A location map preserves dependency aliases."""
    if locations is not None and (source.is_symlink() or (source in locations and locations[source] != target)):
        installed = snapshot_path(physical_path(source), locations, excluded)
        snapshot.link(source, target, installed)
    elif source.is_dir():
        if snapshot is None:
            target.mkdir(parents=True, exist_ok=True)
        else:
            snapshot.mkdir(target)
        for path in source.iterdir():
            if path not in excluded:
                copy_dependency(path, target / path.name, locations, excluded, snapshot)
        # The snapshot owner must be able to install aliases and remove the tree.
        target.chmod(stat.S_IMODE(source.stat().st_mode) | stat.S_IRWXU)
    else:
        if snapshot is not None and os.path.lexists(target):
            raise FileExistsError(f'Dependency snapshot name collision copying {source} to {target}')
        shutil.copy2(source, target)


def external_location(root):
    # Mirror only selected paths. Relative loads between them keep their original layout.
    return Path('external') / root.relative_to(root.anchor)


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
        missing = unavailable_external_library(manifest)
        if missing is not None:
            raise ValueError(f'External dependency is missing or has incompatible architectures: {missing}')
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
    previous_snapshot = source.parent / 'dependencies'
    # Preserve relative load commands between all previously published roots.
    previous_roots = {previous_snapshot / name for name in ('gkylsoft', 'external')
                      if (previous_snapshot / name).is_dir()}
    roots.update(previous_roots)
    previous_manifest = previous_snapshot / 'manifest.json'
    if sys.platform == 'darwin' and previous_roots and previous_manifest.is_file():
        # A direct restore also needs the original requirements. Rediscovering
        # loads after a host upgrade can no longer see a slice that disappeared.
        missing = unavailable_external_library(json.loads(previous_manifest.read_text()))
        if missing is not None:
            raise ValueError(f'External dependency is missing or has incompatible architectures: {missing}')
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
    copied = set()
    canonical_copies = {}
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.dependencies-', dir=physical_path(destination.parent)))
    try:
        # Choose fixed snapshot locations by physical path, so a second
        # configured spelling of PREFIX cannot move it to the external mirror.
        physical_prefix = physical_path(original_prefix)
        layout = {physical_path(root): Path(root.name) for root in previous_roots}
        if not system_path(original_prefix) and previous_snapshot / 'gkylsoft' not in previous_roots:
            layout.setdefault(physical_prefix, Path('gkylsoft'))
        for root in sorted(roots, key=lambda path: (len(path.parts), str(path))):
            fixed_root = root == original_prefix or root in previous_roots
            if not fixed_root and any(parent in copied for parent in root.parents):
                continue
            canonical = physical_path(root)
            if canonical in canonical_copies:
                mappings[str(root)] = str(canonical_copies[canonical])
                continue
            if canonical in stage.parents:
                raise ValueError(f'Dependency destination is inside its source: {root}')
            relative = layout.get(canonical) or external_location(canonical)
            target = destination / relative
            copied.add(root)
            canonical_copies[canonical] = target
            mappings[str(root)] = str(target)
            mappings[str(canonical)] = str(target)
        # Plan all roots first: a link can point into a different copied dependency.
        excluded = {physical_prefix / name for name in ('gkeyll', 'gkeyll-results')}
        locations = {}
        root_aliases = {}
        # Lexically separate configured roots can resolve to the same subtree.
        # Keep its physical path in the outer tree so that launchers can use "..".
        for root in sorted(canonical_copies, key=lambda path: len(path.parts)):
            target = stage / canonical_copies[root].relative_to(destination)
            installed = snapshot_path(root, locations, excluded)
            if installed is None:
                locations[root] = target
            elif installed != target:
                root_aliases[target] = (root, installed)
        if snapshot_path(physical_prefix, locations, ()) is not None:
            for child in physical_prefix.iterdir():
                lower = child.with_name(child.name.lower())
                if child != lower and lower in excluded and same_entry(child, lower):
                    excluded.add(child)
        targets, resource_links = external_targets(locations, excluded, stage)
        for root in targets:
            if snapshot_path(root, locations, excluded) is None:
                locations[root] = stage / external_location(root)
        snapshot = Snapshot(stage)
        for target, (root, installed) in root_aliases.items():
            snapshot.mkdir(target.parent)
            snapshot.link(root, target, installed)
        for root, target in locations.items():
            snapshot.mkdir(target.parent)
            if root in resource_links:
                physical = resource_links[root]
                installed = snapshot_path(physical, locations, excluded)
                if installed is None:
                    # This directory was reached through a launcher resource link.
                    # Its selected children are copied separately into the mirror.
                    if not physical.is_dir():
                        raise ValueError(f'Missing copied launcher resource: {physical} ({root})')
                    installed = stage / external_location(physical)
                    snapshot.mkdir(installed)
                snapshot.link(root, target, installed)
            else:
                copy_dependency(root, target, locations, excluded, snapshot)
            mappings[str(root)] = str(destination / target.relative_to(stage))
        # ADAS is a runtime dependency inside the otherwise excluded Gkeyll
        # installation. Snapshot it separately, including for system prefixes.
        adas_dir = ''
        if adas_source.is_dir():
            relative = Path('data/adas')
            copy_dependency(adas_source, stage / relative, snapshot=snapshot)
            adas_dir = str(destination / relative)
        external_files = relocate_macho(stage, destination, mappings, snapshot.alias_dirs, locations)
        def configured_path(value):
            mapped = remap(value, mappings)
            if mapped != value and (stage / Path(mapped).relative_to(destination)).exists():
                return mapped
            # A case-sensitive destination may require the source's stored spelling.
            canonical = str(physical_path(Path(value)))
            actual = remap(canonical, mappings)
            return mapped if actual == canonical else actual

        paths = {name: configured_path(str(Path(value))) for name, value in paths.items()}
        libdirs = list(dict.fromkeys(value for name, value in paths.items() if 'LIB_DIR' in name))
        mpi_home = ''
        if 'CONF_MPI_LIB_DIR' in paths:
            source_home = dependency_root(Path(values['CONF_MPI_LIB_DIR']))
            mpi_home = configured_path(str(source_home))
            if not mpiexec:
                mpiexec = str(source_home / 'bin/mpiexec')
        if mpiexec and Path(mpiexec).is_absolute() and Path(mpiexec).is_file():
            mpiexec = configured_path(mpiexec)
        else:
            mpiexec = remap(mpiexec, mappings)
        manifest = dict(source_config=str(source), source_sha256=digest,
                        mappings=mappings, paths=paths, library_dirs=libdirs,
                        mpi_home=mpi_home, mpiexec=mpiexec,
                        adas_dir=adas_dir, external_runtime_files=external_files)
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
        copy_dependency(Path(manifest['adas_dir']), prefix / 'gkeyll/share/adas')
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
