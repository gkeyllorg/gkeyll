# Set up Gkeyll Jenkins CI

Use this guide to install personal, Slurm, or team CI, or to update an existing
installation created by this setup helper. Existing managed installations keep
their accounts, builds, and caches when switching to GitHub Apps. Fresh installs
require an empty Jenkins home and CI root; the helper does not adopt unrelated
Jenkins installations or erase directories.

Jenkins configuration is terminal-driven. GitHub App registration and approval
happen in GitHub's browser interface. The Jenkins browser is optional for running
and inspecting builds.

## Prerequisites and platform differences

Install Jenkins **2.580.3**, Java **21**, Bash, Python 3.9 or newer, Git, curl,
and the machine's compiler/build tools. Keep the tested Jenkins version and
locked plugins; setup does not upgrade the Jenkins package or install toolchains.

| Requirement | macOS | Linux |
| --- | --- | --- |
| Personal/team service | Homebrew `jenkins-lts` | systemd `jenkins`, or site-installed service |
| Service account | Usually your login account | Usually a dedicated `jenkins` account |
| Java | Homebrew JDK 21 | Site JDK 21 |
| Personal machine scripts | `machines/mkdeps.macos.sh`, `machines/configure.macos.sh` | `machines/mkdeps.linux.sh`, `machines/configure.linux.cpu.sh` |
| Slurm controller | Use the cluster host and existing CLI launcher | Use the cluster host and existing CLI launcher |

Configure personal/team services to use the selected Jenkins home, Java, and
`--httpListenAddress=127.0.0.1 --httpPort=PORT`. Interactive shell exports do not
necessarily reach a service. Inspect the Homebrew service definition on macOS;
on Linux inspect `systemctl cat jenkins` and use `systemctl edit jenkins` for
persistent overrides. Setup does not rewrite services.

Run setup and later CLI commands as the controller's OS account. On Linux, for
example, use `sudo -u jenkins -H /absolute/checkout/ci/jenkins/gkeyll-ci.sh ...`.
Slurm runs as your cluster account. Keep existing SSH tunnels and loopback access.

## Register and approve a GitHub App

Each operator creates one App and can use it for personal, Slurm, and team
installations on several machines. Each machine publishes a separate Check.

1. In your personal GitHub settings, open **Developer settings → GitHub Apps →
   New GitHub App**. Choose a unique name, such as `gkeyll-ci-yourname`, and use
   the Gkeyll repository URL as the homepage.
2. Request repository permissions **Checks: read and write**, **Contents:
   read-only**, and **Pull requests: read-only**. Metadata access is automatic.
   Request no organization permissions. Disable webhooks; no receiver or public
   Jenkins URL is required. Allow installation on **Any account** so the App can
   be installed on `gkeyllorg`.
3. Send the installation link/request to a Gkeyll administrator. The administrator
   reviews the owner and permissions, then installs the App on **only
   `gkeyllorg/gkeyll`**. Repository administrators may install directly if the
   organization's policy permits it.
4. Record the App ID. Generate a private key in the App's settings. Use a separate
   key for each Jenkins installation; the App owner manages these keys, not the
   repository administrator. Download the PEM file to the controller machine.
5. Store the key outside checkouts, user-owned with mode 600, in a mode-700
   directory. Never put its contents in commands, repository files, or logs.

Keys for the same App have the same App authority; separate keys allow independent
revocation, not per-machine access restrictions. An organization-owned App is also
supported for centrally maintained machines.

## Prepare the local configuration

Copy the appropriate template from `ci/jenkins/setup_examples/` outside the
checkout, for example to `~/.config/gkeyll/jenkins/setup_personal.sh`. Set its
directory to mode 700 and the file to mode 600. This Bash file is trusted operator
code; use assignments and quoted absolute paths.

Set the Jenkins/Java paths, CI root, toolchain PATH, platform settings, and:

```sh
GKEYLL_CI_SETUP_GITHUB_APP_ID=123456
GKEYLL_CI_SETUP_GITHUB_APP_OWNER=gkeyllorg
GKEYLL_CI_SETUP_GITHUB_APP_PRIVATE_KEY_FILE="$HOME/.config/gkeyll/jenkins/github-app.pem"
GKEYLL_CI_RUNNER_ID=alice-mac
```

Choose a stable runner ID unique among the repository's CI installations: 1–64
letters, digits, dots, underscores, or hyphens, beginning with a letter or digit.
Use IDs such as `alice-stellar-cpu` or `bob-lab`. Several machines can share one
App and run simultaneously; each needs a distinct runner ID.

Administrator credentials authenticate to Jenkins; App credentials authenticate
to GitHub. They are separate. Jenkins generates short-lived App tokens; do not
supply an installation token manually. Keep private-key inputs separate from
Jenkins configuration, helper state, and authentication output files.

## Personal installation

1. Prepare the service and configuration above using `setup_personal.sh`.
   Select the Mac or Linux machine scripts and explicit noninteractive PATH.
2. Preview, then prepare the installation:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh personal setup --config /protected/setup_personal.sh --dry-run
   ./ci/jenkins/gkeyll-ci.sh personal setup --config /protected/setup_personal.sh
   ```

   Missing initial administrator passwords prompt on a terminal. Noninteractive
   setup needs the protected password file in advance.
3. When prompted, start Jenkins with `brew services start jenkins-lts` on Mac,
   or `sudo systemctl start jenkins` on Linux. Rerun the same setup command.
4. If plugins need a restart, use `brew services restart jenkins-lts` or
   `sudo systemctl restart jenkins`, then rerun setup. Repeat until ready.
5. Verify with `./ci/jenkins/gkeyll-ci.sh personal setup --check`, then request
   your first build with `personal run --pr 1234 --follow`.

Setup configures accounts, plugins, credentials, job parameters, and Dark Theme.
It does not submit numerical builds. See the [personal guide](README.personal.md)
for normal operation.

## Slurm installation

1. Log into the controller/login host. Install Java, tmux, Slurm client tools,
   and site prerequisites. Choose fresh storage visible at the same paths on
   the controller and compute nodes.
2. Copy `setup_slurm.sh` outside the checkout. Select `GKEYLL_CI_CLUSTER`, Java,
   CI root, scheduler account/QoS, and your App settings and runner ID. Use the
   shipped profile's resource defaults unless your site requires overrides.
3. Run `./ci/jenkins/gkeyll-ci.sh slurm setup --config /protected/setup_slurm.sh
   --dry-run`, then the same command without `--dry-run`.
4. Follow the helper's launcher/restart instructions and rerun setup until ready.
   Use the existing Slurm controller launcher, not a laptop Homebrew service.
5. Run `./ci/jenkins/gkeyll-ci.sh slurm setup --check`, then
   `./ci/jenkins/gkeyll-ci.sh slurm run --pr 1234 --follow`.

Keep the agent-reachable controller URL independent of laptop tunnel URLs.
The [Slurm guide](README.slurm_cluster.md) describes profiles, allocations,
SSH access, and adding CPU/GPU sites. App keys stay on the controller; they are
not inputs to batch jobs.

## Team installation

1. Prepare a controller service as above and a separate low-privilege SSH agent
   account. Install Java and build tools on the agent; configure SSH access and
   verified host keys. The helper does not create OS accounts or install SSH.
2. Copy `setup_team.sh` outside the checkout. Set controller paths, agent host,
   user, Java, remote workspace, key and known-hosts inputs, App settings, and a
   unique runner ID such as `alice-lab`.
3. Preview with `./ci/jenkins/gkeyll-ci.sh team setup --config
   /protected/setup_team.sh --dry-run`, then apply without `--dry-run`.
4. Follow service start/restart instructions as for personal CI. Rerun setup
   until the agent and configuration checks pass.
5. Run `./ci/jenkins/gkeyll-ci.sh team setup --check`, then inspect `team active`
   or trigger `team scan`.

The controller has zero build executors; the SSH agent defaults to one. Setup
creates the trusted bootstrap and enables discovery after checks pass. Discovery
can schedule builds; each independent team installation tests eligible PRs rather
than sharing out work. Several operators may provide team machines using their
own Apps. See the [team guide](README.team_workstation.md) for operation.

## Update an existing managed installation

Do not reset Jenkins to adopt App reporting. Wait for builds and queued items to
finish, then edit the installation's existing configuration. Add the App settings
and runner ID above. Remove obsolete `GKEYLL_CI_SETUP_GITHUB_USER` and
`GKEYLL_CI_SETUP_GITHUB_TOKEN_FILE` assignments; PATs are no longer needed.

Run `gkeyll-ci.sh PLATFORM setup --config /protected/config.sh --dry-run`, then
apply without `--dry-run`. Follow any restart instruction and rerun until ready.
Setup preserves installation identity and history and refuses busy updates.
The last successful configuration selection is reused by subsequent commands.
Before the first successful setup, always pass `--config` explicitly.

Setup keeps protected backups of changed configuration and records progress.
On interruption, correct the reported problem and rerun with the same file.
Do not remove established authentication to force a bootstrap or change the
administrator username in an existing installation. Browser edits to managed
settings are overwritten by setup.

## Results and maintenance

GitHub Checks contain the report; CI no longer posts report comments or legacy
commit statuses. Historical comments remain. Check names include mode and runner
ID, so simultaneous machines remain visible. Reports are also archived as
`ci-report.md`; a GitHub outage does not discard the numerical outcome. Abrupt
controller termination can leave an unfinished Check.

To rotate an App key, generate a replacement in GitHub, replace the protected
input file, rerun setup while idle, verify reporting, then revoke the old key.
No repository installation approval is needed for another machine using the
same approved App. Permission increases require administrator review.

For GitHub authentication errors, check App ID, approved repository access,
private key, and permissions. For Jenkins authentication errors, check the
separate CLI auth file and service account. Keep administrator credentials off
build agents; the helper provisions a restricted cache-reader identity.

Local automated tests cover setup and report behavior. Real GitHub publication,
fork-PR visibility, Linux services, SSH-agent deployment, and CPU/GPU Slurm runs
must be verified on their actual sites before changing required-check rules.
