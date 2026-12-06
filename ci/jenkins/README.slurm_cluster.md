# Jenkins CI on Slurm clusters

Slurm CI runs Gkeyll unit and regression tests in cluster allocations. Select a
CPU or GPU profile for your site, install a private Jenkins controller on a
permitted host, then use `gkeyll-ci.sh slurm COMMAND` to submit and inspect runs.

Reports are available locally without a GitHub App. You can later
[enable GitHub Checks](README.setup.md#enable-github-reporting-later) with a shared
or individual App key. Each installation needs a unique runner ID, such as
`alice-stellar-cpu`. Local reporting still requires network access.

A profile contains Bash settings for resources, paths and build commands. Each
cluster keeps its own submitted Slurm scripts for module loading, environment
preparation and test launching. The shared Jenkins Pipeline handles builds,
submission, comparison with a baseline, cancellation and reports.

- First setup: [choose a profile](#choose-a-profile), then [install and configure Jenkins](#install-the-controller).
- Daily use: [run and inspect builds](#operating-the-cluster-ci).
- Configuration: [change settings](#changing-settings), including walltime, or consult the [complete profile reference](slurm-clusters/README.md#shell-profile-reference).
- New sites: [add a cluster](#add-a-cluster) and follow the [site script contract](#site-script-contract).
- Troubleshooting: [retained data and cleanup](#retained-data-and-cleanup).

## Choose a profile

Run on a permitted login-side host with Bash, Python 3, Git, curl, tmux, Linux
`ss`, Slurm client tools and a Java installation compatible with your Jenkins
release (the shipped setups use Java 21). Python must be available before site
modules load. The Jenkins agent must be able to submit jobs under your account.
Use shared storage with filesystem locks: workspaces, installations and trusted
CI files must have the same absolute paths on the agent and compute nodes.

For a first installation, use a new empty Jenkins home and CI root. Update an
existing helper-managed installation in place through the shared setup guide;
App reporting does not require clearing caches. Unmanaged older installations
are not adopted. Back up Jenkins configuration outside purgeable scratch storage.

| Profile | Unit / serial resources | Parallel resources | Compilation |
| --- | --- | --- | --- |
| [Stellar CPU](slurm-clusters/slurm_ci_profile_stellar_cpu.sh) | 1 task; 4 / 8 CPUs; no GPUs | 4 tasks, 1 CPU each | Agent; Stellar Intel toolchain |
| [Perlmutter GPU](slurm-clusters/slurm_ci_profile_perlmutter_gpu.sh) | 1 task, 32 CPUs, 1 GPU | 4 tasks, 8 CPUs and 1 GPU per task | Agent; Perlmutter CUDA/NCCL toolchain |
| [StellarAI GPU](slurm-clusters/slurm_ci_profile_stellarai_gpu.sh) | 1 task, 4 CPUs, 1 GPU | 4 tasks, 1 CPU each; 4 GPUs on one node | Agent; StellarAI CUDA/NCCL toolchain |

All profiles use one node. Their default walltimes are 30 minutes for unit
jobs and 4 hours for each serial or parallel regression job. For another site,
[create a profile](#add-a-cluster) before continuing.

The examples below are settings to copy into your protected `setup_slurm.sh`
configuration; they are not additional setup commands. Replace placeholder
paths, QoS values, and accounts with those approved for your site. `GKEYLL_CI_CLUSTER`
selects `slurm-clusters/slurm_ci_profile_PROFILE.sh`.

### Stellar CPU example

For Stellar CPU:

```sh
GKEYLL_CI_CLUSTER=stellar_cpu
GKEYLL_CI_ROOT=/scratch/gpfs/$USER/gkeyll_ci
JAVA_HOME=/usr/lib/jvm/java-21-openjdk-21.0.13.0.9-1.1.el8.x86_64
SLURM_CI_QOS='your-qos'
# Set this only if your allocation requires an account:
SLURM_CI_ACCOUNT='your-account'
```

The root and Java path above are also the profile defaults. Override Java if
the installed path changes. Choose a QoS/account permitted for your allocation.

### Perlmutter GPU example

For Perlmutter GPU:

```sh
GKEYLL_CI_CLUSTER=perlmutter_gpu
GKEYLL_CI_ROOT=/pscratch/sd/${USER:0:1}/$USER/gkeyll_ci
JAVA_HOME=/absolute/path/to/your/java21
SLURM_CI_ACCOUNT='your-project'
```

Perlmutter has no profile default for the root or Java path; supply both.
If you use an OpenJDK installation managed by the site's Spack module, load it
in your login shell and obtain its path:

```sh
module load spack
spack load openjdk@21
spack location --install-dir openjdk@21
```

Copy the resulting absolute path into `JAVA_HOME` in the setup configuration.

The profile requests `shared` QoS and the `gpu` constraint. Account, resource
and walltime requests must fit your site's scheduler policy.

### StellarAI GPU example

For a permitted StellarAI host with the GPU build toolchain:

```sh
GKEYLL_CI_CLUSTER=stellarai_gpu
GKEYLL_CI_ROOT=/scratch/gpfs/$USER/gkeyll_ci_stellarai_gpu
JAVA_HOME=/absolute/path/to/your/java21
SLURM_CI_QOS='your-gpu-qos'
# Set this only if your allocation requires an account:
SLURM_CI_ACCOUNT='your-account'
```

Supply the shared root and Java path; this profile has no defaults for them.
Choose a GPU QoS that permits the requested walltimes. The profile selects the
`gpu` partition and uses the three `machines/*stellarai-gpu.sh` build/environment
files. Compilation runs on the Jenkins agent; use a host permitted for builds
that can also execute the resulting Emerald Rapids CPU code. The configure
script targets CUDA architecture 100. Check current host access and GPU QoS
names in the [StellarAI site guide](https://researchcomputing.princeton.edu/systems/stellarai).

The submitted scripts unload `anaconda3/2026.7` after loading the environment
and set `UCX_TLS=sm,cuda_copy,self`, matching `machines/jobScript.stellarai-gpu.sh`.
Anaconda remains available during dependency installation for ADAS downloads.
Parallel regressions use `mpirun`, four ranks and four GPUs on one node; keep
this allocation on one node because these UCX transports do not span nodes.
Serial regressions run one at a time on one GPU (`SLURM_CI_SERIAL_JOBS=1`).

The reviewed CI revision must contain the profile and submitted scripts, and
both candidate and baseline must contain the StellarAI machine files. Local
profile edits alone do not update an existing Jenkins installation.

## Install the controller

Follow the [shared prerequisites](README.setup.md#prerequisites-and-platform-differences),
[configuration preparation](README.setup.md#prepare-the-local-configuration),
and [Slurm installation steps](README.setup.md#slurm-installation). That sequence
covers the fresh shared root, Jenkins WAR location, setup/restart cycle, and
first build. The helper starts the controller through tmux and configures the
job, credentials, environment, parameters, and theme. No Jenkins browser
configuration or initialization build is required.

For an installation already created by the helper, use
[the managed update procedure](README.setup.md#update-a-managed-installation).

## Operating the cluster CI

Run from the repository root on the controller host, as the account that ran
setup. After successful setup, the wrapper restores the saved profile and
connection settings. It does not infer a profile from the hostname.

To test a PR against its target branch:

```sh
./ci/jenkins/gkeyll-ci.sh slurm run --pr 1234 --follow
```

Alternatively, select both revisions:

```sh
./ci/jenkins/gkeyll-ci.sh slurm run \
  --candidate-ref feature --baseline-ref main --follow
```

Replace example refs and numbers with your own. After the run starts, use its
build number to inspect results:

```sh
./ci/jenkins/gkeyll-ci.sh slurm active
./ci/jenkins/gkeyll-ci.sh slurm recent --limit 5
./ci/jenkins/gkeyll-ci.sh slurm info --build 42
./ci/jenkins/gkeyll-ci.sh slurm artifact --build 42 --fetch
```

Open `gkeyll-ci-build-42/ci-report.md` for the shared
[advisory comparisons](README.md#advisory-comparisons), or `ci-report-details.md`
for complete comparison details. Execution context is collected inside compute
allocations. Use `slurm follow --build 42` to reconnect
to a running console, or `slurm status --queue ID` while a run is still queued.

`run` returns a queue ID; `--follow` streams the console. Ctrl-C stops following
without aborting the build. Cancel with `abort --queue ID` or `abort --build
NUMBER`. Use `gkeyll-ci.sh slurm COMMAND --help` for command-specific flags.

In **Build with Parameters**, set `CANDIDATE_PR`, or both `CANDIDATE_REF` and
`BASELINE_REF`. Candidates must contain their baseline; use
`--allow-behind-candidate` / `ALLOW_BEHIND_CANDIDATE` only for intentional
historical comparisons. For one-build acknowledgments, add
`--ok2fail accepted-tests.txt` to the CLI command or upload a local file through
`GKEYLL_CI_OK2FAIL_FILE` in the browser. Without an explicit upload, CI discovers
revision-matched GitHub comments. An uploaded empty file acknowledges nothing.
See [Numerical regression differences](README.md#numerical-regression-differences).

## Changing settings

Edit `ci/jenkins/slurm-clusters/slurm_ci_profile_PROFILE.sh` to change defaults
for that profile; see the [available options and defaults](slurm-clusters/README.md#shell-profile-reference).
Commit the change to the reviewed CI revision Jenkins loads (normally `main`).
An uncommitted local edit, or an edit only in the candidate PR, does not change
Jenkins's profile.

For installation-specific overrides, edit the protected local Bash configuration
and rerun `slurm setup --dry-run`, `slurm setup`, and `slurm setup --check`.
The applied settings reach Jenkins through setup; shell changes alone do not
update its persistent environment. Running builds retain their configuration.

### Example: increase Perlmutter walltime

In `slurm-clusters/slurm_ci_profile_perlmutter_gpu.sh`, add:

```sh
SLURM_CI_UNIT_TIME=01:00:00
SLURM_CI_SERIAL_TIME=08:00:00
SLURM_CI_PARALLEL_TIME=08:00:00
```

This requests one hour for each unit job and eight hours for each regression
job, including separate baseline-creation and candidate-comparison submissions.
It is not an overall Pipeline timeout. Use `SLURM_CI_BUILD_TIME` for compilation
jobs only when `SLURM_CI_BUILD_LOCATION=slurm`. `SLURM_CI_SERIAL_TEST_TIMEOUT`
is a separate timeout for an individual serial regression test, in seconds.

Validate the local edit with your account/QoS environment set:

```sh
GKEYLL_CI_CLUSTER=perlmutter_gpu ./ci/jenkins/gkeyll-ci.sh slurm validate
```

Check `UNIT_TIME`, `SERIAL_TIME`, `PARALLEL_TIME` and the `--time=...` allocation
arguments. After deploying the change, inspect the new Jenkins build's
`ci-slurm-profile.json` artifact to confirm its actual settings. Local validation
does not read Jenkins's environment overrides.

## Add a cluster

1. Choose a profile ID using letters, digits, underscores or hyphens, starting
   with a letter or digit. `personal`, `team` and `slurm` are reserved.
2. Copy a shipped profile to `ci/jenkins/slurm-clusters/slurm_ci_profile_PROFILE.sh`.
   Update its display name, root, Java and machine scripts. Job/cache
   names default to the new ID; remove or replace copied identity overrides.
3. Create the site's unit, serial and parallel scripts in the same folder,
   starting from the shipped examples. Set `SLURM_CI_UNIT_SCRIPT`,
   `SLURM_CI_SERIAL_SCRIPT` and `SLURM_CI_PARALLEL_SCRIPT` to their paths.
   Customize preparation and launching, and set allocations in the profile.
   Remove inherited GPU requests/constraints for a CPU profile.
4. If compilation is not permitted on the agent, set
   `SLURM_CI_BUILD_LOCATION=slurm`, supply `SLURM_CI_BUILD_SCRIPT` and configure
   its resources using the contract below.
5. Export `GKEYLL_CI_CLUSTER=PROFILE` and required account/QoS values. Run
   `./ci/jenkins/gkeyll-ci.sh slurm validate`, then follow the installation
   steps. The trusted CI revision must contain the new profile and site scripts;
   machine scripts must exist in both tested source revisions.
6. Complete [verification](#verification-before-enabling-a-profile).

No shared-code edits or cluster-name switch are needed for a new profile.
Use separate profiles and cache namespaces for different CPU/GPU toolchains.

## Site script contract

### Scripts submitted to Slurm

`slurm-submit.sh` runs on the Jenkins agent and passes the profile's resource
arguments and selected site script to `sbatch`. The scripts below execute on
compute nodes; each regression script runs for baseline creation on a cache
miss and again for candidate comparison.

| Profile option | Stellar CPU script | Perlmutter GPU script | StellarAI GPU script |
| --- | --- | --- | --- |
| `SLURM_CI_UNIT_SCRIPT` | [slurm-unit-tests.stellar_cpu.sh](slurm-clusters/slurm-unit-tests.stellar_cpu.sh) | [slurm-unit-tests.perlmutter_gpu.sh](slurm-clusters/slurm-unit-tests.perlmutter_gpu.sh) | [slurm-unit-tests.stellarai_gpu.sh](slurm-clusters/slurm-unit-tests.stellarai_gpu.sh) |
| `SLURM_CI_SERIAL_SCRIPT` | [slurm-serial-regression-tests.stellar_cpu.sh](slurm-clusters/slurm-serial-regression-tests.stellar_cpu.sh) | [slurm-serial-regression-tests.perlmutter_gpu.sh](slurm-clusters/slurm-serial-regression-tests.perlmutter_gpu.sh) | [slurm-serial-regression-tests.stellarai_gpu.sh](slurm-clusters/slurm-serial-regression-tests.stellarai_gpu.sh) |
| `SLURM_CI_PARALLEL_SCRIPT` | [slurm-parallel-regression-tests.stellar_cpu.sh](slurm-clusters/slurm-parallel-regression-tests.stellar_cpu.sh) | [slurm-parallel-regression-tests.perlmutter_gpu.sh](slurm-clusters/slurm-parallel-regression-tests.perlmutter_gpu.sh) | [slurm-parallel-regression-tests.stellarai_gpu.sh](slurm-clusters/slurm-parallel-regression-tests.stellarai_gpu.sh) |

Keep site module loads, unloads, runtime exports and launch commands in these
scripts, before test execution. Do not duplicate profile resources in `#SBATCH`
directives. Preserve `set -euo pipefail` and propagate preparation/test failures.
Parallel regression drivers launch MPI tests using manifest cuts: provide enough
resources, retain the `parallel-c-4` results directory, and do not wrap the
driver in an outer MPI launch.

### Inputs and outputs

The Pipeline exports `CI_WORKSPACE`, candidate/baseline source directories
(`CI_CANDIDATE_DIR`, `CI_BASELINE_DIR`) and installation prefixes
(`CI_CANDIDATE_PREFIX`, `CI_BASELINE_PREFIX`) as appropriate for the job type.
Regression scripts receive `CI_REGRESSION_MODE` (`baseline-create` or
`candidate-check`) and `CI_TRUSTED_CHECKER`; serial scripts also receive
`CI_SERIAL_REGRESSION_JOBS` and `CI_SERIAL_REGRESSION_TEST_TIMEOUT`.
`CI_SLURM_CPUS_PER_TASK` and `CI_SLURM_GPUS_PER_TASK` describe the allocation.
All resolved scalar `SLURM_CI_*` settings are inherited. Unit payloads receive
`CI_UNIT_DIR` and `CI_UNIT_LABEL` (`candidate` or `baseline`); write results to
`$CI_WORKSPACE/$CI_UNIT_LABEL-unit-results.txt` and duration to
`$CI_WORKSPACE/$CI_UNIT_LABEL-unit-test-seconds.txt`. Keep the trusted reporter
wrapper around build/test commands so their observations are captured on the
machine that executes them.

Submitted scripts and the checker come from the pinned trusted snapshot.
Preserve the shipped scripts' summary/timing filenames, including
`ci-serial-regression-summary.txt`, `ci-parallel-regression-summary.txt`, and
candidate/baseline `*-serial-c-*` / `*-parallel-c-*` timing files. The checker
receives the frozen `$CI_WORKSPACE/ci-ok2fail-effective.txt` input, the summary
path, and the baseline results directory. It does not read checkout-local lists. Use the shipped scripts as
executable examples of the full contract.

### Compilation inside Slurm

With `SLURM_CI_BUILD_LOCATION=slurm`, each build operation submits your
`SLURM_CI_BUILD_SCRIPT`. That script prepares its environment and calls the
shared helper:

```sh
#!/bin/bash -l
set -euo pipefail
# Site-specific preparation here.
bash "$CI_BUILD_HELPER"
```

The helper receives `CI_BUILD_ACTION` (`deps`, `configure`, `unit`, `install`,
`serial-compile`, `parallel-compile`), `CI_BUILD_SOURCE`, `CI_BUILD_PREFIX`,
`CI_BUILD_LABEL` and `CI_WORKSPACE`. It sources `SLURM_CI_ENV_SCRIPT` and uses
the machine scripts in the corresponding candidate/baseline tree. The environment
script must initialize any required module functions. Each operation completes
before its dependent stage.

## Retained data and cleanup

On cache misses, cluster CI compiles and runs baseline unit tests as well as
baseline regressions, matching personal/team coverage. Their warnings, results,
timings, and context are saved with the baseline. This adds unit build/test work
and potentially scheduler waiting when creating a cache; cache hits reuse the
saved observations without another baseline build or run. Partial observations
are exported before a failed baseline is removed.

Baseline caches are checked against a fingerprint of the build/test settings
and trusted CI revision. A configuration change can cause a rebuild; active
baseline users finish before their data is replaced. Controller paths/ports and
display identity are excluded from the fingerprint. Each build archives its
resolved `ci-slurm-profile.json` and keeps trusted files under
`$GKEYLL_CI_ROOT/cache-control/BUILD_TAG/trusted` until activity-checked cleanup.

Cache cleanup queries Jenkins and Slurm before deleting old data. Unknown
activity preserves files. Workspaces remain available for later cleanup; do not
manually remove a tree used by a running job. Jenkins artifacts contain the final
outcome, also published to GitHub when App reporting is enabled. Retained
candidate diagnostics are captured
before cache finalization; the final report follows cleanup so it includes failures.

### Cancellation and process cleanup

The helper records a unique ownership token before submission. It and the
Pipeline finalizer use one cleanup routine to verify jobs by token, user and
workspace, even if submission was interrupted before its numeric ID was saved.
Scheduler checks do not rely on old or incomplete status files. Failed or
interrupted submissions attempt cancellation; successful runs verify that
allocations have ended. Ownership/status records are archived.

[Jenkins handles agent-side build abortion](https://www.jenkins.io/doc/book/using/aborting-a-build/);
[`scancel` terminates compute allocations](https://slurm.schedmd.com/scancel.html).
Site scripts must keep work inside their allocation and wait for background
tasks. The persistent controller and tmux session remain running between builds.

Forced Jenkins termination, an unavailable scheduler, or acceptance after
recovery polling ends can prevent immediate cleanup. Ownership records and
workspaces are retained for retry. After restoring access, run:

```sh
CI_WORKSPACE=/absolute/path/to/retained/workspace \
  bash /absolute/path/to/reviewed/ci/jenkins/slurm-submit.sh cleanup
```

For diagnosis, inspect Jenkins artifacts, `squeue --me`, and the controller log
at `$GKEYLL_CI_ROOT/logs/jenkins.log`; attach with
`tmux attach -t "${JENKINS_SESSION:-gkeyll_ci}"`.

## Verification before enabling a profile

Run focused local checks from the repository root:

```sh
python3 -m unittest discover -s ci/jenkins -p 'test_*.py'
bash ci/jenkins/test_baseline_cache.sh
java -cp /path/to/groovy-all.jar groovy.ui.GroovyMain ci/jenkins/test_slurm_pipeline.groovy
```

The Groovy fixtures exercise bootstrap, cache reuse/builds, failures and cleanup
with mocked Pipeline steps, and syntax-check reached shell steps. Use Jenkins's
Groovy JAR. These checks do not validate site modules, storage visibility,
scheduler policy or actual CPU/GPU execution.

Before enabling a new site, try its machine/build scripts in a disposable shared
checkout. In live Jenkins, run a same-SHA candidate/baseline comparison through
unit, serial and parallel jobs, then repeat to confirm a baseline-cache hit.
Abort short queued and running jobs and an agent-side compilation. Verify that
allocations and test/compiler processes disappear after completion or abort.
