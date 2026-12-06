# Set up Gkeyll Jenkins CI

Start with local reporting: install Jenkins, run CI, and inspect its reports
without a GitHub App or waiting for a GitHub administrator. You can enable GitHub
Checks later by adding App credentials and rerunning setup. No reinstall is
needed; accounts, jobs, build history, caches, and runner identity are preserved.

Use this guide for personal, Slurm, or team installations created by the setup
helper. A fresh installation needs an empty Jenkins home and CI root. The helper
does not adopt unrelated Jenkins installations or erase directories. If you
already used this helper, follow [update a managed installation](#update-a-managed-installation)
instead of copying a fresh template over your configuration.

Read the prerequisites and configuration instructions, then follow the section
for [personal](#personal-installation), [Slurm](#slurm-installation), or
[team](#team-installation) CI. Commands assume the repository root as the current
directory. Replace example paths, PR numbers, and build numbers before running
them. OS administration rights may be needed to install software or create
service accounts.

| Task | Where it happens |
| --- | --- |
| Configure Jenkins and update the installation | CLI |
| Run CI and inspect or download results | CLI; Jenkins browser is optional |
| Register an optional App, approve access, and issue keys | GitHub browser, by the App/organization administrator |
| Add an acquired App key to Jenkins | CLI |

## Prerequisites and platform differences

Install Jenkins **2.580.3**, Java **21**, Bash, Python 3.9 or newer, Git, curl,
and the machine's compiler/build tools. Keep the tested Jenkins version and
locked plugins; setup does not upgrade the Jenkins package or install toolchains.
Both local and GitHub reporting use the same plugins, including Dark Theme.
A package manager's latest Jenkins version may differ from the supported version;
verify it before proceeding. For Slurm, use the WAR file described below.

| Requirement | macOS | Linux |
| --- | --- | --- |
| Personal/team service | Homebrew `jenkins-lts` | systemd `jenkins`, or site-installed service |
| Service account | Usually your login account | Usually a dedicated `jenkins` account |
| Java | Homebrew JDK 21 | Site JDK 21 |
| Personal machine scripts | `machines/mkdeps.macos.sh`, `machines/configure.macos.sh` | `machines/mkdeps.linux.sh`, `machines/configure.linux.cpu.sh` |
| Slurm controller | Run on the cluster host using the CLI launcher | Run on the cluster host using the CLI launcher |

Configure personal/team services to use the selected Jenkins home, Java, and
`--httpListenAddress=127.0.0.1 --httpPort=PORT`. Interactive shell exports do not
necessarily reach a service. Inspect the Homebrew service definition on macOS;
on Linux inspect `systemctl cat jenkins` and use `systemctl edit jenkins` for
persistent overrides. Setup does not rewrite services. Keep a fresh service
stopped until the setup helper asks you to start it. If package installation
already started Jenkins, stop it and select a new empty home for this setup.

Run setup and later CLI commands as the controller's OS account. On Linux, for
example, use `sudo -u jenkins -H /absolute/checkout/ci/jenkins/gkeyll-ci.sh ...`.
Slurm runs as your cluster account. On systems with a dedicated controller
account, run configuration-file commands as that account too: `$HOME`, file
ownership, and the saved CLI selection must all refer to it.

Local reporting still needs internet access to fetch source, dependencies, and
public PR/ancestry information. It means reports stay in Jenkins, not offline
execution. Jenkins login and any team-agent SSH credentials are still required.

## Prepare the local configuration

Copy the appropriate template from `ci/jenkins/setup_examples/` outside the
checkout. For a personal installation:

```sh
mkdir -p "$HOME/.config/gkeyll/jenkins"
chmod 700 "$HOME/.config/gkeyll/jenkins"
cp ci/jenkins/setup_examples/setup_personal.sh "$HOME/.config/gkeyll/jenkins/setup_personal.sh"
chmod 600 "$HOME/.config/gkeyll/jenkins/setup_personal.sh"
```

Use `setup_slurm.sh` or `setup_team.sh` for those platforms. Edit the copied
file to set Jenkins/Java paths, CI root, toolchain PATH, platform settings, and
`GKEYLL_CI_RUNNER_ID`. This Bash file is trusted operator code; use assignments
and quoted absolute paths. Choose the Jenkins administrator username with
`GKEYLL_CI_SETUP_ADMIN_USER` now; it is part of the installation identity and
cannot be changed by rerunning setup. Leave the optional App settings commented
out. The runner ID identifies this machine's reports; it is separate from the
Jenkins login and GitHub account names.

Choose a stable runner ID unique among the repository's CI installations: 1–64
letters, digits, dots, underscores, or hyphens, beginning with a letter or digit.
Examples are `alice-mac`, `alice-stellar-cpu`, and `bob-lab`. Keep this ID when
adding GitHub reporting; simultaneous machines need distinct IDs.

## Personal installation

1. Prepare the service and copied `setup_personal.sh` configuration above.
   Select the Mac or Linux machine scripts and a PATH containing the build tools
   when Jenkins runs without your interactive shell startup files.
2. Preview, then prepare the installation:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh personal setup --config "$HOME/.config/gkeyll/jenkins/setup_personal.sh" --dry-run
   ./ci/jenkins/gkeyll-ci.sh personal setup --config "$HOME/.config/gkeyll/jenkins/setup_personal.sh"
   ```

   A missing initial administrator password prompts on a terminal. For
   noninteractive setup, set `GKEYLL_CI_SETUP_ADMIN_PASSWORD_FILE` to an existing,
   owner-only password file. Setup creates the Jenkins CLI authentication file.
3. When prompted, start Jenkins with `brew services start jenkins-lts` on Mac,
   or `sudo systemctl start jenkins` on Linux. Rerun the same setup command,
   including `--config`. Use `--check` alone only after setup has succeeded.
4. If plugins need a restart, use `brew services restart jenkins-lts` or
   `sudo systemctl restart jenkins`, then rerun setup. Repeat until ready.
5. Verify and run a selected PR:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh personal setup --check
   ./ci/jenkins/gkeyll-ci.sh personal run --pr 1234 --follow
   ```

6. Use the build number printed by `run` to inspect and fetch results:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh personal info --build 1
   ./ci/jenkins/gkeyll-ci.sh personal artifact --build 1 --fetch
   ```

Setup itself does not submit personal builds. Open the downloaded `ci-report.md`
for the report, or use the build's Jenkins artifact page. The
[personal guide](README.personal.md) covers candidate/baseline selection and
normal operation. Enable GitHub reporting later using the steps below.

## Slurm installation

1. Log into the controller/login host. Install Java, tmux, Slurm client tools,
   and site prerequisites. Choose fresh storage visible at the same paths on
   the controller and compute nodes. Use the [profile selection guide](README.slurm_cluster.md#choose-a-profile)
   to choose the CPU/GPU profile and its settings.
2. Copy and protect `setup_slurm.sh` as above. Set `GKEYLL_CI_CLUSTER`, Java,
   CI root, scheduler account/QoS, and runner ID. Leave App settings commented
   out. Use the shipped resource defaults unless your site requires overrides.
   Download Jenkins **2.580.3** as a WAR file and place it at
   `$GKEYLL_CI_ROOT/jenkins.war`, using the root path from this configuration.
   The fresh CI root may contain this WAR; leave the Jenkins home empty and do
   not start the controller manually before setup.
3. Preview and apply:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh slurm setup --config "$HOME/.config/gkeyll/jenkins/setup_slurm.sh" --dry-run
   ./ci/jenkins/gkeyll-ci.sh slurm setup --config "$HOME/.config/gkeyll/jenkins/setup_slurm.sh"
   ```

4. Follow the helper's launcher/restart instructions and rerun setup until ready.
   Use the Slurm controller launcher, not a laptop Homebrew service.
5. Verify, run, and retrieve results, replacing the example PR/build numbers:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh slurm setup --check
   ./ci/jenkins/gkeyll-ci.sh slurm run --pr 1234 --follow
   ./ci/jenkins/gkeyll-ci.sh slurm info --build 1
   ./ci/jenkins/gkeyll-ci.sh slurm artifact --build 1 --fetch
   ```

Keep the agent-reachable controller URL independent of laptop tunnel URLs.
If you later enable GitHub reporting, the key stays on the controller and is
not an input to batch jobs.

## Team installation

1. Prepare a controller service as above and a separate low-privilege SSH agent
   account. Install Java and build tools on the agent; configure SSH access and
   verify the host key. Keep the agent unable to read the controller's home or
   administrator credentials. The helper does not create OS accounts or install
   SSH. The controller may use macOS or Linux; select build scripts for the
   agent's OS.
2. Copy and protect `setup_team.sh`. Set controller paths, agent host/user/Java,
   remote workspace, SSH private-key path, verified public host-key file, and a
   unique runner ID such as `alice-lab`. The host-key file contains the algorithm
   and base64 public key as shown in the template. Leave the optional App settings
   commented out. For a Mac controller, change the template's Linux service and
   home settings to match Homebrew. The template assumes the agent is on the same
   host under a different account; for a remote agent, also provide a
   `CI_JENKINS_LOCAL_URL` that the agent can reach.
3. Preview and apply:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh team setup --config "$HOME/.config/gkeyll/jenkins/setup_team.sh" --dry-run
   ./ci/jenkins/gkeyll-ci.sh team setup --config "$HOME/.config/gkeyll/jenkins/setup_team.sh"
   ```

4. Follow service start/restart instructions as for personal CI. Rerun setup
   until the agent and configuration checks pass.
5. Verify and inspect discovery:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh team setup --check
   ./ci/jenkins/gkeyll-ci.sh team scan
   ```

   The scan lists discovered child jobs. See the [team guide](README.team_workstation.md#automatic-pr-jobs)
   to inspect automatic `PR-NUMBER` builds; `team active` defaults to the `main`
   child.
6. Run an explicit comparison through `main` and retrieve its results:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh team run --pr 1234 --follow
   ./ci/jenkins/gkeyll-ci.sh team info --build 1
   ./ci/jenkins/gkeyll-ci.sh team artifact --build 1 --fetch
   ```

The controller has zero build executors; the SSH agent defaults to one. Setup
enables discovery after checks pass, which can schedule builds automatically.
Each independent team installation tests eligible PRs; controllers do not share
out work. The [team guide](README.team_workstation.md) explains child jobs and
remote access. App credentials can be added later without replacing the agent
or controller.

## Enable GitHub reporting later

Obtain the App ID and a private key from a Gkeyll App administrator, or register
an individual App using the administrator procedure below. No PAT or manually
generated installation token is needed; Jenkins renews short-lived tokens.

1. Store the PEM key outside checkouts and build workspaces, owned by the
   controller's OS account. Use a mode-700 directory and mode-600 key file.
   Keep it separate from Jenkins configuration/state and authentication outputs.
2. Add these settings to the existing protected setup configuration:

   ```sh
   GKEYLL_CI_SETUP_GITHUB_APP_ID=123456
   GKEYLL_CI_SETUP_GITHUB_APP_OWNER=gkeyllorg
   GKEYLL_CI_SETUP_GITHUB_APP_PRIVATE_KEY_FILE="$HOME/.config/gkeyll/jenkins/github-app.pem"
   ```

3. Wait for running builds and queued items to finish. Rerun the setup command
   with that configuration. For personal CI:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh personal setup --config "$HOME/.config/gkeyll/jenkins/setup_personal.sh" --dry-run
   ./ci/jenkins/gkeyll-ci.sh personal setup --config "$HOME/.config/gkeyll/jenkins/setup_personal.sh"
   ./ci/jenkins/gkeyll-ci.sh personal setup --check
   ```

   For Slurm/team, use `slurm`/`team` and the corresponding setup file. Follow
   any requested restart and rerun until ready.
4. Run CI and inspect the commit or PR's Checks. The name is
   `Gkeyll / personal / RUNNER`, `Gkeyll / slurm / RUNNER`, or
   `Gkeyll / team / RUNNER`. Local artifacts remain available as before.

Providing both App ID and key path enables publication. Supplying only one, an
unreadable key, or an invalid App configuration is an error; setup does not
silently fall back to local reporting. The owner setting alone does not enable
publication. Existing configurations with valid App settings keep reporting.

There is no reporting-mode switch. To return to local reporting, remove both
App ID and key-path assignments, including any shell overrides, and rerun setup
while idle. Stored credentials remain unused and key files are not deleted.
Reports from previous local builds are not published retroactively. Local runs
cannot satisfy required GitHub Checks.

## Update a managed installation

Keep any old acknowledgment list you still need as a local file before updating
the checkout: the tracked default list is retired. No historical entries are
activated automatically. Follow the shared
[acknowledgment workflow](README.md#numerical-regression-differences) to submit a
file or publish a revision-matched GitHub comment.

Edit the existing protected configuration, wait for builds and queued work to
finish, and rerun setup. For personal CI:

```sh
./ci/jenkins/gkeyll-ci.sh personal setup --dry-run
./ci/jenkins/gkeyll-ci.sh personal setup
./ci/jenkins/gkeyll-ci.sh personal setup --check
```

Use `slurm` or `team` for those installations. To select a different configuration
file, pass `--config /absolute/path/to/config.sh` explicitly. Follow any restart
instructions and rerun setup until ready.

Setup installs the acknowledgment plugins and managed team polling job when
needed. Advisory comparison reports need no additional plugins or settings.
Existing caches remain usable; naturally rebuilt baselines collect the saved
observations. Cluster baseline creation now also compiles and runs baseline unit
tests. Accounts, history, credentials, and caches are preserved.

Setup keeps protected backups and progress records. After an interruption, correct the reported problem and rerun with the same file.
The last successfully applied configuration is reused by subsequent CLI
commands. Before the first successful setup, always pass `--config` explicitly.
Do not remove authentication to force a bootstrap or change the administrator
username in an existing installation. Browser edits to managed settings are
overwritten by setup.

## Results and troubleshooting

Every run archives its report as `ci-report.md`, plus logs, timings, and available
regression artifacts. GitHub-enabled runs also maintain `ci-check-run.json` and
publish a Check. CI does not post report comments or legacy commit statuses;
historical comments remain. Publication failure warns without discarding the
numerical result or local artifacts. Abrupt controller termination may leave an
unfinished Check or prevent final artifacts from being written.

Required PR/ancestry lookups remain mandatory in both modes. Anonymous GitHub
requests share a [60-request/hour public-IP limit](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api).
The helper retries briefly when permitted, then reports the retry/reset time
instead of skipping validation. Team discovery also uses anonymous access.
Wait and retry, or obtain an App key for the pipeline's authenticated reads.

For GitHub authentication errors, check App ID, installation/repository access,
private key, and permissions. For Jenkins authentication errors, check the
separate CLI auth file and service account. Keep administrator credentials off
build agents; setup provisions a restricted cache-reader identity.

Local tests cover setup, reporting, and pipeline behavior. Real App publication,
fork-PR visibility, Linux services, SSH agents, and CPU/GPU Slurm execution need
site verification before changing required-check rules.

## Administer the optional App

For the group, use one organization-owned App and distribute one private key per
user. Users can reuse their key on several runners; separate runner IDs keep
their reports distinct. Individual Apps are also supported with the same setup
inputs and permissions.

1. In the organization's GitHub settings, open **Developer settings → GitHub
   Apps** and register the App. Use the Gkeyll repository URL as its homepage.
   For an individual App, register in personal settings and allow installation
   on **Any account** so it can be installed on `gkeyllorg`.
2. Request repository permissions **Checks: read and write**, **Contents:
   read-only**, and **Pull requests: read-only**. Metadata access is automatic.
   Request no organization permissions and disable webhooks; no public Jenkins
   receiver is required.
3. An authorized administrator reviews and installs the App on **only
   `gkeyllorg/gkeyll`**. Individual App owners send their installation request
   to a Gkeyll administrator for approval.
4. Generate a private key for each user, record its fingerprint/recipient, and
   deliver the PEM securely together with the App ID. Users do not need access
   to App settings. Adding another runner using that App needs no new repository
   installation approval.
5. Delegate App management to additional trusted administrators so key requests
   do not depend on one person. [App managers](https://docs.github.com/en/apps/maintaining-github-apps/about-github-app-managers)
   can manage App settings; that role does not itself grant installation rights.

GitHub permits [up to 25 keys per App](https://docs.github.com/en/apps/creating-github-apps/authenticating-with-a-github-app/managing-private-keys-for-github-apps).
Leave room for rotation. Keys do not expire automatically. To rotate, distribute
a replacement, update the protected key file and rerun setup on every affected
runner, verify reporting, then revoke the old key. Revoke compromised keys
promptly; their users can switch to local reporting while awaiting replacements.

Keys for one App share its reporting authority. Separate keys support independent
revocation, not separate permissions or protected Check names. If official team
Checks become merge requirements, use a separate App whose keys are limited to
the maintainers of those runners. Review permission increases separately.
