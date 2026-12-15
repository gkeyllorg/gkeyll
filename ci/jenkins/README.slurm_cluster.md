# Jenkins CI on Slurm clusters

Slurm CI runs Gkeyll unit and regression tests in cluster allocations. Select a
CPU or GPU profile for your site, install a private Jenkins controller on a
permitted host, then use `gkeyll-ci.sh slurm COMMAND` to submit and inspect runs.

An App key is optional. Start with local reports and
[enable GitHub reporting later](README.setup.md#enable-github-reporting-later).

- First setup: [choose a profile](#choose-a-profile), then [install and configure Jenkins](#install-the-controller).
- Daily use: [run and inspect builds](#operating-the-cluster-ci).
- Configuration: [change settings](#changing-settings), including walltime, or consult the [complete profile reference](slurm-clusters/README.md#shell-profile-reference).
- New sites: [add a cluster](#add-a-cluster) and follow the [site script contract](slurm-clusters/README.md#site-script-contract).
- Troubleshooting: [retained data and cleanup](#retained-data-and-cleanup).

## Choose a profile

Run on a permitted login-side host with Bash, Python 3.9 or newer, Git, curl,
tmux, Linux `ss`, Slurm client tools and a Java installation compatible with
your Jenkins release (the shipped setups use Java 21). Before using the CLI for
setup or other commands, select a suitable `python3`; on module-based clusters,
load the site's Python or Anaconda module first.

Browser-triggered Slurm builds load only the Python or Anaconda module listed
in the selected machine environment script for Jenkins-side Python commands.
The Jenkins agent must be able to submit jobs under your account.

Build and test jobs load the full machine environment separately. Its Python
must also be 3.9 or newer, with NumPy for ADAS cache access and downloads.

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
GKEYLL_CI_ROOT=/scratch/gpfs/$USER/gkeyll_ci/jenkins
JAVA_HOME=/usr/lib/jvm/java-21-openjdk-21.0.13.1.2-1.1.el8.x86_64
SLURM_CI_QOS='your-qos'
# Set this only if your allocation requires an account:
SLURM_CI_ACCOUNT='your-account'
```

Check the Java path on your host and choose a permitted QoS/account.

### Perlmutter GPU example

For Perlmutter GPU:

```sh
GKEYLL_CI_CLUSTER=perlmutter_gpu
GKEYLL_CI_ROOT=/pscratch/sd/${USER:0:1}/$USER/gkeyll_ci/jenkins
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
GKEYLL_CI_ROOT=/scratch/gpfs/$USER/gkeyll_ci/jenkins
JAVA_HOME=/usr/lib/jvm/java-21-openjdk
SLURM_CI_QOS='your-gpu-qos'
# Set this only if your allocation requires an account:
SLURM_CI_ACCOUNT='your-account'
```

Supply the shared root and Java path; this profile has no defaults for them.
Choose a GPU QoS that permits the requested walltimes. Use an agent host permitted
for compilation and capable of running the Emerald Rapids CPU build. Keep the
parallel allocation on one node with four GPUs, and serial regressions at one
worker. Both tested revisions need the `machines/*stellarai-gpu.sh` files.
Check host access and QoS names in the
[StellarAI site guide](https://researchcomputing.princeton.edu/systems/stellarai).

## Install the controller

Follow the [shared prerequisites](README.setup.md#prerequisites-and-platform-differences),
[configuration preparation](README.setup.md#prepare-the-local-configuration),
and [Slurm installation steps](README.setup.md#slurm-installation). Complete the
setup/restart cycle and `setup --check` before submitting your first build.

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

Open `gkeyll-ci-build-42/ci-report.md`, then follow
[inspect a result](README.md#inspect-a-result) for additional diagnostics. In
Jenkins, open the build's **Console Output** or **Artifacts**. With App reporting
enabled, open its `Gkeyll / slurm / RUNNER` Check on GitHub.

Use `slurm follow --build 42` to reconnect to a running console, or
`slurm status --queue ID` while a run is still in the Jenkins queue. Once a batch
job is submitted, use `squeue --me` to check its Slurm queue state; Jenkins queue
IDs, Jenkins build numbers, and Slurm job IDs are separate identifiers.

`run` returns a queue ID; `--follow` streams the console. Ctrl-C stops following
without aborting the build. Cancel with `abort --queue ID` or `abort --build
NUMBER`. Use `gkeyll-ci.sh slurm COMMAND --help` for command-specific flags.

In **Build with Parameters**, set `CANDIDATE_PR`, or both `CANDIDATE_REF` and
`BASELINE_REF`. Candidates must contain their baseline; use
`--allow-behind-candidate` / `ALLOW_BEHIND_CANDIDATE` only for intentional
historical comparisons.

For expected numerical or output layout changes, follow the shared
[acknowledgment workflow](README.md#regression-differences). To supply a list for
one build, add `--ok2fail accepted-tests.txt` to the CLI command or select a local
file in **GKEYLL_CI_OK2FAIL_FILE** in Jenkins. Without a file, CI looks for matching
GitHub comments; an empty upload acknowledges nothing.

For browser access from your laptop, open an SSH tunnel to the controller host.
For the default port 8080:

```sh
ssh -N -L 8080:127.0.0.1:8080 your-account@controller-host
```

Then open `http://127.0.0.1:8080` locally. Substitute your configured port if it
differs; keep running the CLI on the controller host with its saved configuration.

## Changing settings

For this installation, edit the protected `setup_slurm.sh` configuration, then
follow [update a managed installation](README.setup.md#update-a-managed-installation).
See the [profile reference](slurm-clusters/README.md#shell-profile-reference) for
available settings. Shell changes alone do not update Jenkins's environment.

### Example: increase Perlmutter walltime

In your protected setup configuration, add:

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

Wait for builds and queued work to finish, then apply and check the configuration:

```sh
./ci/jenkins/gkeyll-ci.sh slurm setup --dry-run
./ci/jenkins/gkeyll-ci.sh slurm setup
./ci/jenkins/gkeyll-ci.sh slurm setup --check
```

Follow any restart instructions. Run a new build and inspect its
`ci-slurm-profile.json` artifact to confirm `UNIT_TIME`, `SERIAL_TIME`,
`PARALLEL_TIME` and the `--time=...` allocation arguments.

To change defaults for everyone using a profile, edit
`slurm-clusters/slurm_ci_profile_PROFILE.sh` instead. Validate with
`GKEYLL_CI_CLUSTER=PROFILE ./ci/jenkins/gkeyll-ci.sh slurm validate`, supplying
required account/QoS environment values. Commit and deploy the profile change;
an uncommitted local edit or candidate-only change does not update Jenkins.

## Retained data and cleanup

Allow extra time for the first build: it creates a baseline cache, including
unit and regression tests. Later builds reuse it. Changes to the baseline or
build/test configuration can require another baseline build.

Fetch needed artifacts before another run; see [retained data](README.md#retained-data-and-cleanup)
for cache paths. Do not manually delete trees used by active Jenkins builds or
Slurm jobs. If cleanup cannot check job activity, it preserves files and reports
an error.

### Cancellation and process cleanup

Cancel through `slurm abort --build NUMBER` and check `squeue --me` afterward.
Leave the controller and its tmux session running between builds. Site scripts
must keep work inside their allocation and wait for background tasks.

If Jenkins or the scheduler was unavailable during cleanup, restore access,
find the affected build's retained workspace, and retry:

```sh
CI_WORKSPACE=/absolute/path/to/retained/workspace \
  bash /absolute/path/to/reviewed/ci/jenkins/slurm-submit.sh cleanup
```

For diagnosis, inspect Jenkins artifacts, `squeue --me`, and the controller log
at `$GKEYLL_CI_ROOT/logs/jenkins.log`; attach with
`tmux attach -t "${JENKINS_SESSION:-gkeyll_ci}"`.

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
   its resources using the [build script contract](slurm-clusters/README.md#compilation-inside-slurm).
5. Export `GKEYLL_CI_CLUSTER=PROFILE` and required account/QoS values. Run
   `./ci/jenkins/gkeyll-ci.sh slurm validate`, then follow the installation
   steps. The trusted CI revision must contain the new profile and site scripts;
   machine scripts must exist in both tested source revisions.
6. Complete [verification](slurm-clusters/README.md#verification-before-enabling-a-profile).

No shared-code edits or cluster-name switch are needed for a new profile.
Use separate profiles and cache namespaces for different CPU/GPU toolchains.
