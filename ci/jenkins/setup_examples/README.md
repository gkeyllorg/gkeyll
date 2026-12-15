# Setup configuration reference

Start with [setup_personal.sh](setup_personal.sh), [setup_slurm.sh](setup_slurm.sh),
or [setup_team.sh](setup_team.sh). Copy the template outside the checkout, edit
it for your machine, and follow the [setup guide](../README.setup.md). This page
lists the settings accepted in that configuration file; you only need to set
those required for your platform or whose defaults you want to change.

## Edit and apply a configuration

Use Bash assignments, with quoted absolute paths for local directories and files.
`export` is not needed. Keep the file owned by the controller's OS account with
mode `600`, in a private directory. For example, to adjust an existing personal
installation's concurrency, add:

```sh
PERSONAL_BUILD_JOBS=3
PERSONAL_REGRESSION_JOBS=4
```

Wait for running builds and queued work to finish, then preview and apply:

```sh
./ci/jenkins/gkeyll-ci.sh personal setup --config "$HOME/.config/gkeyll/jenkins/setup_personal.sh" --dry-run
./ci/jenkins/gkeyll-ci.sh personal setup --config "$HOME/.config/gkeyll/jenkins/setup_personal.sh"
./ci/jenkins/gkeyll-ci.sh personal setup --check
```

Use `slurm` or `team` and its configuration path for those platforms. Follow any
start/restart instructions and rerun setup until ready. Editing the file alone
does not change Jenkins. After successful setup, `--config` can be omitted to
reuse the saved path.

Defaults below come from the setup helper and pipelines; a template may already
select a different value. Exported environment settings override file assignments,
which override defaults. For Slurm, profile defaults apply before setup-file
and environment overrides. Bash expressions are evaluated when the file is
read; overriding one value afterward does not recalculate paths derived from it.
Prefer editing the file for persistent changes.

The accepted names are defined in [`jenkins_setup.py`](../jenkins_setup.py).
Do not put build parameters such as `CANDIDATE_PR`, `BASELINE_REF`, or
`GKEYLL_CI_OK2FAIL_FILE` in this file; supply them when [running CI](../README.md#run-and-follow-a-build).
Unrecognized configuration settings are rejected. To set the build tool search
path, use `GKEYLL_CI_SETUP_TOOLCHAIN_PATH`, rather than relying on an interactive
shell's startup files.

CI uses `python3` and requires Python 3.9 or newer. Setup and client commands
use the invoking shell's PATH and fail early if its `python3` is too old. On
module-based clusters, load a suitable Python or Anaconda module before using
the CLI.

Browser-triggered Slurm builds select the Python module from the machine
environment script. Personal and team builds check the agent's configured
Python before building. `GKEYLL_CI_SETUP_TOOLCHAIN_PATH` sets the Jenkins build
environment's initial PATH.

Slurm build and test jobs load their full machine environments, which can
select a different Python interpreter.

The interpreter used for ADAS cache access and downloads must have NumPy.
Check `python3 --version` and `python3 -c 'import numpy'` in the actual build
environment (after loading the machine modules for Slurm). A virtual environment
placed first in the configured toolchain PATH can supply Python and packages,
but does not override later module loads. Installing NumPy for the controller's
Python alone does not ensure that the Slurm build interpreter has it.

## Controller, storage, and identity

| Variable | Platforms | Default | How to use it |
| --- | --- | --- | --- |
| `JENKINS_HOME` | All | Required | Absolute Jenkins home. Use an empty directory for a fresh installation. |
| `JAVA_HOME` | All | Required; Slurm may supply it through the profile | Absolute Java 21 installation directory containing executable `bin/java`. |
| `GKEYLL_CI_ROOT` | All | Required; Slurm may supply it through the profile | Absolute CI storage root, writable by the build account. On Slurm it must be shared with compute nodes at the same path. |
| `JENKINS_PORT` | All | `8080`, or Slurm profile value | HTTP port, 1–65535. Configure a personal/team service to listen on the same port. The team template selects `8082`. |
| `JENKINS_URL` | All | `http://127.0.0.1:$JENKINS_PORT` | Setup/CLI controller URL. Setup requires an HTTP(S) loopback URL without embedded credentials. |
| `JENKINS_JOB` | All | `gkeyll-ci-personal`, `gkeyll-ci-team-workstation`, or Slurm profile value | Managed job name. For team setup, use the parent multibranch name, not a `PR-NUMBER` child. |
| `JENKINS_SESSION` | Slurm | Profile value; shared default `gkeyll_ci` | tmux session used by the Slurm controller launcher. Unused for personal/team services. |
| `GKEYLL_CI_RUNNER_ID` | All | Required | Stable, unique machine/report ID: 1–64 letters, digits, dots, underscores or hyphens, starting with a letter or digit. |
| `GKEYLL_CI_CLUSTER` | Slurm | Required | Profile ID, such as `stellar_cpu`, `perlmutter_gpu`, or `stellarai_gpu`. |
| `GKEYLL_CI_TRUSTED_REF` | All | `main` | Administrator-managed CI revision; keep the default for normal installations. |
| `CI_JENKINS_LOCAL_URL` | All | `JENKINS_URL` | Controller HTTP(S) URL reachable from the build agent for cache activity checks. Set an agent-reachable address for a remote team agent. |
| `JENKINS_CLI_AUTH_FILE` | All | `$HOME/.config/gkeyll/jenkins/PLATFORM.auth` | Absolute destination for the administrator CLI credential created by setup. Keep separate from secret input files and build workspaces. |
| `CI_JENKINS_READ_AUTH_FILE` | All | `$GKEYLL_CI_ROOT/jenkins-read.auth` | Absolute destination for the restricted cache-reader credential. For team CI, it must be accessible on the agent. Setup provisions it; do not substitute administrator credentials. |

Here `PLATFORM` is `personal`, `slurm`, or `team`, and `$HOME` belongs to the
controller OS account. Choose the installation identity before first setup:
platform, cluster ID, Jenkins home, CI root, job name, administrator username,
and node name cannot be changed in place. The team agent working directory is
also fixed. Changing one requires a fresh installation.

## Administrator, service, and workspace

| Variable | Platforms | Default | How to use it |
| --- | --- | --- | --- |
| `GKEYLL_CI_SETUP_ADMIN_USER` | All | `ci-admin` | Initial Jenkins administrator username. Choose before first setup; use letters, digits, underscores, dots or hyphens, starting with a letter or digit. Reserved system/cache-reader identities are rejected. |
| `GKEYLL_CI_SETUP_ADMIN_PASSWORD_FILE` | All | `$HOME/.config/gkeyll/jenkins/PLATFORM.password` | Absolute path to the initial password file. Supply an owner-only file for noninteractive setup; otherwise setup prompts on a terminal and creates it. |
| `GKEYLL_CI_SETUP_EXECUTORS` | All | `1` | Positive number of Jenkins build executors: controller executors for personal/Slurm, SSH-agent executors for team. Team controllers stay at zero. This is separate from compiler/test worker counts. |
| `GKEYLL_CI_SETUP_WORK_DIR` | All | `$GKEYLL_CI_ROOT/workspace`; team uses a sibling directory named `ROOT-workspace` | Workspace base for personal/Slurm jobs, or the team's absolute agent working directory. The team path must be outside the CI root. Keep workspaces separate from credentials and Jenkins-managed storage. |
| `GKEYLL_CI_SETUP_TOOLCHAIN_PATH` | All | Setup process's `PATH` | PATH installed for build commands, including the team SSH agent. Include Git, Python, CMake, and the selected toolchain; the team value must make sense on the agent host. |
| `GKEYLL_CI_SETUP_SERVICE_MANAGER` | Personal/team | `brew` on macOS; `systemd` otherwise | Selects the service commands printed by setup. Allowed values are `brew` and `systemd`; setup does not rewrite the service definition. Slurm uses its tmux launcher instead. |
| `GKEYLL_CI_SETUP_SERVICE_NAME` | Personal/team | `jenkins-lts` on macOS; `jenkins` otherwise | Homebrew formula or systemd service name used in start/restart instructions. |

For example, if a team CI root is `/srv/gkeyll-ci`, the default agent working
directory is `/srv/gkeyll-ci-workspace`. Keep input secret files, generated CLI
credentials, and the cache-reader credential at distinct paths. Secret inputs
must be absolute, owner-only files; see the [setup guide](../README.setup.md#prepare-the-local-configuration)
for file preparation.

## Optional GitHub App

Leave App ID and key path unset for local reporting. To enable GitHub Checks,
set both and follow [enable GitHub reporting](../README.setup.md#enable-github-reporting-later).

| Variable | Platforms | Default | How to use it |
| --- | --- | --- | --- |
| `GKEYLL_CI_SETUP_GITHUB_APP_ID` | All | Empty | Positive numeric App ID. Supply together with the private-key path. |
| `GKEYLL_CI_SETUP_GITHUB_APP_OWNER` | All | `gkeyllorg` | Installation owner. The current setup supports `gkeyllorg`. |
| `GKEYLL_CI_SETUP_GITHUB_APP_PRIVATE_KEY_FILE` | All | Empty | Absolute path to the protected PEM private key on the controller, outside build workspaces. |

The `*_GITHUB_CREDENTIAL_ID` options below select Jenkins credential names; they
are not tokens or keys. They default to `gkeyll-github` when an App is configured
and are cleared by setup when reporting is local.

Two additional names are accepted by the parser but have no effect in the current
App-based setup. Leave them unset:

| Variable | Default | Status |
| --- | --- | --- |
| `GKEYLL_CI_SETUP_GITHUB_USER` | Empty | Obsolete; does not configure App reporting. |
| `GKEYLL_CI_SETUP_GITHUB_TOKEN_FILE` | Empty | Obsolete; no PAT/token file is used. |

## Personal build settings

| Variable | Default | How to use it |
| --- | --- | --- |
| `PERSONAL_NODE_LABEL` | `personal` | Jenkins node label used for personal builds. |
| `PERSONAL_MKDEPS_SCRIPT` | Required | Repository-relative dependency-build script, such as `machines/mkdeps.macos.sh` or `machines/mkdeps.linux.sh`. |
| `PERSONAL_CONFIGURE_SCRIPT` | Required | Repository-relative configure script, such as `machines/configure.macos.sh` or `machines/configure.linux.cpu.sh`. |
| `PERSONAL_BUILD_JOBS` | `3` | Positive `make -j` count for unit builds, regression builds, and installation. Dependency scripts control their own compilation settings. |
| `PERSONAL_REGRESSION_JOBS` | `1` | Positive worker count for serial C regressions. This does not set unit-test concurrency or reduce MPI rank counts. |
| `PERSONAL_MPI_HOME` | Each build tree's `gkylsoft/openmpi` | MPI installation supplied as `MPI_HOME` to build scripts. When using an external installation, also set `PERSONAL_MPIEXEC` explicitly. |
| `PERSONAL_MPIEXEC` | Each build tree's `gkylsoft/openmpi/bin/mpiexec` | Executable path for parallel regressions. Set a path, not a command with arguments. |
| `PERSONAL_GITHUB_CREDENTIAL_ID` | `gkeyll-github` with App; empty otherwise | Jenkins App credential ID. |
| `PERSONAL_STATUS_CONTEXT` | `continuous-integration/jenkins/personal-HOST` | Internal report context; the GitHub Check name uses the runner ID. Usually leave unset. |

Script paths must exist in the checkout, contain no `..`, and pass `bash -n`.
Use scripts suitable for the machine on which Jenkins builds. Personal/team
MPI regressions currently run one test at a time with each test's full rank
count; the serial worker setting does not impose a total core ceiling.

## Team workstation settings

Set these paths and toolchain choices for the **agent**, which may differ from
the controller. The SSH key and host-key input files stay on the controller.

| Variable | Default | How to use it |
| --- | --- | --- |
| `TEAM_WORKSTATION_NODE_LABEL` | `team` | Label used for team builds. The template sets `gkeyll-agent`. |
| `TEAM_WORKSTATION_MKDEPS_SCRIPT` | Required | Repository-relative dependency-build script for the agent's OS. |
| `TEAM_WORKSTATION_CONFIGURE_SCRIPT` | Required | Repository-relative configure script for the agent's toolchain. |
| `TEAM_WORKSTATION_BUILD_JOBS` | `3` | Positive `make -j` count, with the same scope as personal builds. |
| `TEAM_WORKSTATION_REGRESSION_JOBS` | `1` | Positive worker count for serial C regressions. |
| `WORKSTATION_MPI_HOME` | Each build tree's `gkylsoft/openmpi` | Team equivalent of `PERSONAL_MPI_HOME`; use this spelling, not `TEAM_WORKSTATION_MPI_HOME`. Set the launcher explicitly for an external MPI installation. |
| `TEAM_WORKSTATION_MPIEXEC` | Each build tree's `gkylsoft/openmpi/bin/mpiexec` | Executable path for parallel regressions. |
| `TEAM_WORKSTATION_GITHUB_CREDENTIAL_ID` | `gkeyll-github` with App; empty otherwise | Jenkins App credential ID; `gkeyll-agent-ssh` is reserved for the agent connection. |
| `TEAM_WORKSTATION_STATUS_CONTEXT` | `continuous-integration/jenkins/team-workstation` | Internal report context; usually leave unset. |
| `GKEYLL_CI_SETUP_NODE_NAME` | `gkeyll-agent` | Managed SSH agent's Jenkins node name, distinct from its scheduling label. Fixed after first setup; leave it unchanged on other platforms too. |
| `GKEYLL_CI_SETUP_AGENT_HOST` | Required for team | SSH hostname or address reachable from the controller. |
| `GKEYLL_CI_SETUP_AGENT_PORT` | `22` | Positive SSH port. |
| `GKEYLL_CI_SETUP_AGENT_USER` | Required for team | Separate, low-privilege OS account used for builds. |
| `GKEYLL_CI_SETUP_AGENT_KEY_FILE` | Required for team | Absolute path to the protected SSH private key on the controller. |
| `GKEYLL_CI_SETUP_AGENT_PASSPHRASE_FILE` | Empty | Absolute path to a protected key-passphrase file, if needed. |
| `GKEYLL_CI_SETUP_AGENT_HOST_KEY_FILE` | Required for team | Absolute path to the verified server public host key: algorithm and base64 key, as shown in the template. |
| `GKEYLL_CI_SETUP_AGENT_JAVA` | Required for team | Absolute path to the Java executable on the agent, e.g. `/path/to/java21/bin/java`. This is an executable, unlike controller `JAVA_HOME`. |
| `GKEYLL_CI_SETUP_SCAN_MINUTES` | `15` | Discovery/acknowledgment polling interval. Below 60, choose a divisor of 60; otherwise choose whole hours dividing 24, up to 1440 minutes. |

## Slurm settings

All settings in the [Slurm profile reference](../slurm-clusters/README.md#shell-profile-reference)
can also be supplied in the setup file. Their defaults come from the selected
profile, falling back to the shared defaults documented there. The complete
set is listed below by group; follow the linked reference for types, allowed
values, resource conflicts, and defaults.

| Group | Accepted variables |
| --- | --- |
| Profile identity | `SLURM_CI_CONFIG_VERSION`, `SLURM_CI_DISPLAY_NAME`, `SLURM_CI_JOB_NAME`, `SLURM_CI_CACHE_NAMESPACE`, `SLURM_CI_STATUS_CONTEXT` |
| Controller | `SLURM_CI_ROOT`, `SLURM_CI_JAVA_HOME`, `SLURM_CI_PORT`, `SLURM_CI_SESSION` |
| Build | `SLURM_CI_ENV_SCRIPT`, `SLURM_CI_MKDEPS_SCRIPT`, `SLURM_CI_CONFIGURE_SCRIPT`, `SLURM_CI_BUILD_LOCATION`, `SLURM_CI_BUILD_JOBS` |
| Regression execution | `SLURM_CI_SERIAL_JOBS`, `SLURM_CI_SERIAL_TEST_TIMEOUT`, `SLURM_CI_MPIEXEC`, `SLURM_CI_MPI_ARGS` |
| Shared scheduler requests | `SLURM_CI_ACCOUNT`, `SLURM_CI_QOS`, `SLURM_CI_PARTITION`, `SLURM_CI_CONSTRAINT`, `SLURM_CI_ACCOUNT_REQUIRED`, `SLURM_CI_QOS_REQUIRED`, `SLURM_CI_SBATCH_EXTRA_ARGS` |
| Per-job scripts/resources | `SLURM_CI_<LANE>_SCRIPT`, `SLURM_CI_<LANE>_NODES`, `SLURM_CI_<LANE>_TASKS`, `SLURM_CI_<LANE>_CPUS_PER_TASK`, `SLURM_CI_<LANE>_GPUS_PER_TASK`, `SLURM_CI_<LANE>_TIME`, `SLURM_CI_<LANE>_MEM`, `SLURM_CI_<LANE>_GRES` |
| Per-job scheduler overrides | `SLURM_CI_<LANE>_ACCOUNT`, `SLURM_CI_<LANE>_QOS`, `SLURM_CI_<LANE>_PARTITION`, `SLURM_CI_<LANE>_CONSTRAINT`, `SLURM_CI_<LANE>_EXTRA_ARGS` |

Replace `<LANE>` with `UNIT`, `SERIAL`, `PARALLEL`, or `BUILD`; for example,
`SLURM_CI_PARALLEL_TIME=08:00:00`. `BUILD` requests apply when compilation uses
Slurm allocations. These two additional variables belong to setup, not the
committed Slurm profile:

| Variable | Default | How to use it |
| --- | --- | --- |
| `SLURM_CI_NODE_LABEL` | Selected profile ID | Label of the Jenkins agent that submits cluster jobs. |
| `SLURM_CI_GITHUB_CREDENTIAL_ID` | `gkeyll-github` with App; empty otherwise | Jenkins App credential ID. |

Within the same source (file or environment), the common aliases
`GKEYLL_CI_ROOT`, `JAVA_HOME`, `JENKINS_PORT`, `JENKINS_JOB`, and `JENKINS_SESSION`
take precedence over `SLURM_CI_ROOT`, `SLURM_CI_JAVA_HOME`, `SLURM_CI_PORT`,
`SLURM_CI_JOB_NAME`, and `SLURM_CI_SESSION`, respectively. Environment overrides
are applied after file settings. Avoid setting both spellings unnecessarily.

Use Bash arrays for extra scheduler options, not a space-separated string:

```sh
SLURM_CI_SBATCH_EXTRA_ARGS=(--reservation=my-reservation)
SLURM_CI_PARALLEL_EXTRA_ARGS=(--gpu-bind=closest)
```

Place arrays in the protected file; shell exports cannot carry them. Setup saves
these values for the pipeline. Do not set generated fields such as
`GKEYLL_CI_SLURM_OVERRIDES_FILE`, `GKEYLL_CI_INSTALLATION_ID`, or `SLURM_CI_PROFILE`.
Inspect a new build's `ci-slurm-profile.json` to confirm the applied resources.
