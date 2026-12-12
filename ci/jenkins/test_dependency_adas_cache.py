"""Focused checks for dependency keys and offline ADAS behavior."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import runpy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dependency_cache
import adas_cache
import prebuilt_config
import github_report
from argparse import Namespace


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source'
        self.source.mkdir()
        for name in (*dependency_cache.BUILD_FILES, 'machines/mkdeps.sh',
                     'machines/configure.sh', 'install-deps/download-adas.sh',
                     'gyrokinetic/data/adas/download_adas.py'):
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        self.processor = self.source / 'gyrokinetic/data/adas/process_adas.py'
        self.processor.write_text('''import os
import urllib.error
from pathlib import Path
ADAS_FILES = {'H': {'acd': 'acd_h.dat', 'zmax': 1}}
if __name__ == '__main__':
    if os.environ.get('ADAS_OFFLINE'):
        raise urllib.error.HTTPError('https://open.adas.ac.uk', 500, 'offline', {}, None)
    Path('acd_h.dat').write_bytes(b'data')
    for table in ('ioniz', 'recomb', 'logT', 'logN'):
        Path(f'{table}_h.npy').write_bytes(b'data')
''')

    def test_dependency_key_changes_with_selected_scripts(self):
        scripts = ('machines/mkdeps.sh', 'machines/configure.sh')
        first = dependency_cache.fingerprint(self.source, scripts, 'personal')
        (self.source / 'install-deps/mkdeps.sh').write_text('changed')
        self.assertNotEqual(first, dependency_cache.fingerprint(self.source, scripts, 'personal'))
        second = dependency_cache.fingerprint(self.source, scripts, 'personal')
        (self.source / 'machines/configure.sh').write_text('changed')
        self.assertNotEqual(second, dependency_cache.fingerprint(self.source, scripts, 'personal'))
        third = dependency_cache.fingerprint(self.source, scripts, 'personal')
        (self.source / 'Makefile').write_text('new library link')
        self.assertNotEqual(third, dependency_cache.fingerprint(self.source, scripts, 'personal'))
        with patch.dict(os.environ, {'ARCH_FLAGS': '-march=haswell'}):
            architecture_key = dependency_cache.fingerprint(self.source, scripts, 'personal')
        with patch.dict(os.environ, {'ARCH_FLAGS': '-march=skylake-avx512'}):
            self.assertNotEqual(architecture_key, dependency_cache.fingerprint(
                self.source, scripts, 'personal'))

    def test_historical_source_uses_current_trusted_slurm_files(self):
        trusted = self.root / 'trusted'
        names = ('ci/jenkins/slurm-build.sh',
                 'ci/jenkins/slurm-clusters/slurm_ci_profile_stellar_cpu.sh')
        for name in names:
            path = trusted / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        self.assertFalse((self.source / names[0]).exists())
        scripts = ('machines/mkdeps.sh', 'machines/configure.sh')
        first = dependency_cache.fingerprint(self.source, scripts, 'stellar_cpu', names, trusted)
        (trusted / names[1]).write_text('updated profile')
        self.assertNotEqual(first, dependency_cache.fingerprint(
            self.source, scripts, 'stellar_cpu', names, trusted))

    def test_openadas_request_and_batch_have_timeouts(self):
        with patch.dict(sys.modules, {'numpy': object()}):
            processor = runpy.run_path(str(HERE.parent.parent / 'gyrokinetic/data/adas/process_adas.py'))
        with patch('urllib.request.urlopen', side_effect=TimeoutError('offline')) as opened:
            with self.assertRaises(TimeoutError):
                processor['fetch_file_urllib']('acd12_h.dat', str(self.root / 'acd.dat'))
            self.assertEqual(opened.call_args.kwargs['timeout'], 30)
        with self.assertRaises(TimeoutError) as caught:
            with adas_cache.download_deadline(0.02):
                time.sleep(0.1)
        self.assertTrue(adas_cache.unavailable(caught.exception))

    def test_dependency_publish_and_private_reuse(self):
        (self.source / 'machines/mkdeps.sh').write_text(
            'mkdir -p "$PREFIX/example/lib" "$PREFIX/example/include" "$PREFIX/newlib/lib"\n'
            'printf original > "$PREFIX/example/lib/libexample.a"\n'
            'printf new > "$PREFIX/newlib/lib/libnew.a"\n')
        (self.source / 'machines/configure.sh').write_text(
            'printf "PREFIX=%s\\nBUILD_APP=moments\\nCC=cc\\nUSE_LAPACK_LITE=1\\n'
            'SUPERLU_INC_DIR=%s/example/include\\nSUPERLU_LIB_DIR=%s/example/lib\\n" '
            '"$PREFIX" "$PREFIX" "$PREFIX" > config.mak\n')
        common = [sys.executable, str(HERE / 'dependency_cache.py'), '--source', str(self.source),
                  '--root', str(self.root / 'dependency-cache'), '--platform', 'personal',
                  '--mkdeps', 'machines/mkdeps.sh', '--configure', 'machines/configure.sh',
                  '--report', str(self.root / 'dependency-report.txt')]
        local_prefix = self.root / 'baseline/gkylsoft'
        env = dict(os.environ, PREFIX=str(local_prefix))
        for script in ('machines/mkdeps.sh', 'machines/configure.sh'):
            built = subprocess.run(['bash', script], cwd=self.source, env=env,
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
        missed = subprocess.run(common[:2] + ['use'] + common[2:], capture_output=True, text=True)
        self.assertEqual(missed.returncode, 3, missed.stderr)
        published = subprocess.run(common[:2] + ['publish'] + common[2:] +
                                   ['--prefix', str(local_prefix)], capture_output=True, text=True)
        self.assertEqual(published.returncode, 0, published.stderr)
        reused = subprocess.run(common[:2] + ['use'] + common[2:] +
                                ['--prefix', str(self.root / 'candidate/gkylsoft')],
                                capture_output=True, text=True)
        self.assertEqual(reused.returncode, 0, reused.stderr)
        self.assertIn(str(self.root / 'candidate/gkylsoft'), (self.source / 'config.mak').read_text())
        self.assertTrue((self.root / 'candidate/dependencies/manifest.json').is_file())
        self.assertTrue(list((self.root / 'candidate/dependencies').rglob('libnew.a')))
        self.assertIn('status=built', (self.root / 'dependency-report.txt').read_text())
        changed_source = self.root / 'changed-candidate'
        shutil.copytree(self.source, changed_source)
        (changed_source / 'machines/mkdeps.sh').write_text('changed candidate build\n')
        changed_command = [str(changed_source) if part == str(self.source) else part for part in common]
        candidate_miss = subprocess.run(changed_command[:2] + ['use'] + changed_command[2:],
                                        capture_output=True, text=True)
        self.assertEqual(candidate_miss.returncode, 3, candidate_miss.stderr)
        (changed_source / 'machines/mkdeps.sh').write_text((self.source / 'machines/mkdeps.sh').read_text())
        (changed_source / 'Makefile').write_text('candidate adds a dependency')
        makefile_miss = subprocess.run(changed_command[:2] + ['use'] + changed_command[2:],
                                      capture_output=True, text=True)
        self.assertEqual(makefile_miss.returncode, 3, makefile_miss.stderr)
        baseline_hit = subprocess.run(common[:2] + ['use'] + common[2:],
                                      capture_output=True, text=True)
        self.assertEqual(baseline_hit.returncode, 0, baseline_hit.stderr)
        new_config = changed_source / 'new-config.mak'
        new_config.write_text((self.source / 'config.mak').read_text()
                              + 'NEWLIB_LIB_DIR=/somewhere/newlib/lib\n')
        with self.assertRaisesRegex(ValueError, 'Unsupported dependency paths'):
            prebuilt_config.write_config(new_config, self.root / 'new-install',
                                         self.root / 'new-dependencies', self.root / 'new-output.mak')
        entry = next((self.root / 'dependency-cache/personal').iterdir())
        if entry.name == '.lock':
            entry = next(path for path in (self.root / 'dependency-cache/personal').iterdir()
                         if path.name != '.lock')
        copied = next((entry / 'dependencies').rglob('libexample.a'))
        copied.write_text('corrupt')
        rejected = subprocess.run(common[:2] + ['use'] + common[2:], capture_output=True, text=True)
        self.assertEqual(rejected.returncode, 3, rejected.stderr)
        shutil.rmtree(entry)
        entry.symlink_to(self.root / 'missing-dependency-cache-entry')
        configured = subprocess.run(['bash', 'machines/configure.sh'], cwd=self.source, env=env,
                                    capture_output=True, text=True)
        self.assertEqual(configured.returncode, 0, configured.stderr)
        rebuilt = subprocess.run(common[:2] + ['publish'] + common[2:] +
                                 ['--prefix', str(local_prefix)], capture_output=True, text=True)
        self.assertEqual(rebuilt.returncode, 0, rebuilt.stderr)
        self.assertTrue((entry / 'manifest.json').is_file())

    def adas(self, offline=False, refresh=False):
        env = dict(os.environ)
        if offline:
            env['ADAS_OFFLINE'] = '1'
        else:
            env.pop('ADAS_OFFLINE', None)
        if refresh:
            env['GKEYLL_CI_ADAS_REFRESH'] = 'true'
        return subprocess.run([sys.executable, str(HERE / 'adas_cache.py'), '--source', str(self.source),
                               '--root', str(self.root / 'cache'), '--prefix', str(self.root / 'install'),
                               '--report', str(self.root / 'report.txt')], env=env, capture_output=True, text=True)

    def test_adas_hit_skips_network_and_code_change_fails_offline(self):
        self.assertEqual(self.adas().returncode, 0)
        self.assertTrue((self.root / 'install/gkeyll/share/adas/ioniz_h.npy').is_file())
        self.assertEqual(self.adas(offline=True).returncode, 0)
        self.assertIn('status=hit', (self.root / 'report.txt').read_text())
        self.assertEqual(self.adas(offline=True, refresh=True).returncode, 0)
        self.assertIn('status=unavailable', (self.root / 'report.txt').read_text())
        (self.source / 'install-deps/mkdeps.sh').write_text('changed')
        failed = self.adas(offline=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn('OpenADAS unavailable', failed.stderr)
        self.assertIn('status=unavailable', (self.root / 'report.txt').read_text())

    def test_dangling_adas_cache_entry_is_replaced(self):
        entry = self.root / 'cache' / adas_cache.digest(self.source)
        entry.parent.mkdir()
        entry.symlink_to(self.root / 'missing-adas-cache-entry')
        result = self.adas()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((entry / 'manifest.json').is_file())
        self.assertFalse(entry.is_symlink())

    def test_outage_is_named_in_github_check_and_report(self):
        old = Path.cwd()
        try:
            os.chdir(self.root)
            Path('ci-candidate-adas-cache.txt').write_text('status=unavailable\nerror=HTTP 500\n')
            self.assertIn('OpenADAS unavailable',
                          github_report.status_description('failure', 'Build dependencies', 0, [], []))
            github_report.build_report(Namespace(platform='personal', context='ci/test',
                result='failure', pr='', output='report.md', github_reporting=True))
            self.assertIn('OpenADAS:** unavailable', Path('report.md').read_text())
            Path('ci-candidate-adas-cache.txt').write_text('status=unavailable\nused_cache=true\n')
            self.assertIn('Passed using cached ADAS data',
                          github_report.status_description('success', '', 0, [], []))
            self.assertNotIn('ADAS download failed',
                             github_report.status_description('failure', 'Unit tests', 1, ['core/test'], []))
        finally:
            os.chdir(old)

    def test_mkdeps_propagates_adas_failure(self):
        scripts = self.root / 'scripts'
        scripts.mkdir()
        shutil.copy2(HERE.parent.parent / 'install-deps/mkdeps.sh', scripts / 'mkdeps.sh')
        (scripts / 'download-adas.sh').write_text('#!/bin/sh\nexit 7\n')
        (scripts / 'download-adas.sh').chmod(0o755)
        result = subprocess.run(['sh', './mkdeps.sh', '--build-adas=yes'], cwd=scripts,
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('ADAS data download failed', result.stdout)

    def test_slurm_runtime_switches_between_candidate_and_baseline(self):
        for role in ('candidate', 'baseline'):
            env_file = self.root / role / 'dependencies/env.sh'
            env_file.parent.mkdir(parents=True)
            env_file.write_text(f'export LD_LIBRARY_PATH={role}:"$LD_LIBRARY_PATH"\n'
                                f'export MPI_HOME={role}\n')
        script = f'''set -euo pipefail
export LD_LIBRARY_PATH=site
. "{HERE / 'slurm-runtime-env.sh'}"
ci_runtime_activate "{self.root / 'candidate'}"
[[ "$LD_LIBRARY_PATH" == candidate:site && "$MPI_HOME" == candidate ]]
ci_runtime_activate "{self.root / 'baseline'}"
[[ "$LD_LIBRARY_PATH" == baseline:site && "$MPI_HOME" == baseline ]]
'''
        result = subprocess.run(['bash', '-c', script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
