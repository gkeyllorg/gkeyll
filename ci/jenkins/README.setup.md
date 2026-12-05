# Terminal setup for Gkeyll Jenkins

Use a fresh dedicated Jenkins controller for one personal, Slurm, or team
installation. Existing controllers are not adopted, migrated, or erased. Setup
runs on the controller machine as its OS account. Jenkins browser configuration
is unnecessary; the browser is optional for submitting and inspecting builds.

## Prerequisites and platform differences

Install Jenkins **2.580.3**, Java **21**, Bash, Python 3.9 or newer, Git, curl, and the host's
compiler/build tools. Install the Jenkins distribution and service before setup,
but do not start an unconfigured service. Package updates must not silently
replace the tested Jenkins baseline. The plugin lock is `jenkins-plugins.json`.

| Setting | Personal macOS | Personal Linux / team Linux |
| --- | --- | --- |
| Installation mechanism | Homebrew packages | Jenkins/distribution packages |
| Service | `brew services` as login user | `systemctl` with installed service account |
| Jenkins OS owner | Usually login user | Usually `jenkins` |
| Java location | Selected Homebrew JDK | Selected system JDK |
| Dependency script | `machines/mkdeps.macos.sh` | `machines/mkdeps.linux.sh` or site script |
| Configure script | `machines/configure.macos.sh` | `machines/configure.linux.cpu.sh` or site script |

Configure the service to use the selected fresh Jenkins home, Java, and
`--httpListenAddress=127.0.0.1 --httpPort=PORT`. Shell exports in an interactive
terminal do not necessarily reach a background service. On Linux inspect
`systemctl cat jenkins` and configure its persistent systemd override through
`systemctl edit jenkins`; preserve unrelated service options. On macOS inspect
the installed Homebrew service configuration and use its supported persistent
environment settings for a custom Jenkins home. Verify these settings before
starting. Setup does not install or rewrite OS services.

Keep configuration outside repository workspaces, owned by the controller
account, mode 600; keep its directory mode 700. Treat Bash configuration as
trusted executable operator code. Templates use assignments; dry-run makes no
helper-owned changes, but cannot prevent side effects in operator-written Bash.

For PAT reporting, create a GitHub PAT with the permissions described in
[Results in GitHub](README.md#results-in-github). This is a GitHub website step,
not Jenkins configuration. Supply a protected token file or use the hidden
first-setup prompt. Never put secret values in shell command arguments.

Setup persists `JENKINS_URL` as Jenkins's canonical URL, which supplies build
links and `BUILD_URL`. Set `CI_JENKINS_LOCAL_URL` separately when the build agent
needs a different URL for cache queries; its default is `JENKINS_URL`. Ordinary
CLI connection overrides do not change the installed canonical URL.

Credential files must be separate from Jenkins configuration and helper-managed
state, and authentication destinations must not alias other inputs or each other.
Reserved service identities are rejected before bootstrap. Managed updates refresh
the reviewed startup hook and credential-file references without resetting
established authentication.

## Personal installation

1. Install prerequisites above without starting Jenkins. Choose a fresh Jenkins
   home and CI root. On Linux run the setup commands as the configured Jenkins
   service account, for example using `sudo -u jenkins -H` with an accessible
   reviewed checkout and controller-owned configuration.
2. Copy `setup_examples/setup_personal.sh` outside the checkout; set mode 600. Edit Java,
   home, CI root, machine scripts, GitHub username and token-file location.
   On Linux change the service manager/name to `systemd`/`jenkins`; on macOS use
   `brew`/`jenkins-lts`. Set the noninteractive toolchain PATH explicitly.
3. Preview and prepare:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh personal setup --config /protected/setup_personal.sh --dry-run
   ./ci/jenkins/gkeyll-ci.sh personal setup --config /protected/setup_personal.sh
   ```

   Missing initial password/PAT files prompt on a terminal. Noninteractive
   installations require protected files in advance.
4. When prompted, start the installed service:

   ```sh
   # macOS
   brew services start jenkins-lts
   # Linux
   sudo systemctl start jenkins
   ```

5. Rerun the same setup command. If plugins require a restart, use the platform's
   service restart command and rerun setup again. Setup resumes without creating
   another administrator or token.
6. Verify and request the first numerical build yourself:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh personal setup --check
   ./ci/jenkins/gkeyll-ci.sh personal run --pr 1234 --follow
   ```

The job parameters exist immediately. No intentionally failing initialization
build is needed. Optional browser access is at the configured loopback URL;
log in with the configured administrator account. Dark Theme is selected.

### Linux account used for later commands

The configuration selection and administrator authentication belong to the
Jenkins service account. Continue running local operational commands as that
same account; a normal login shell does not inherit its selection or token:

```sh
sudo -u jenkins -H /absolute/reviewed/checkout/ci/jenkins/gkeyll-ci.sh personal setup --check
sudo -u jenkins -H /absolute/reviewed/checkout/ci/jenkins/gkeyll-ci.sh personal run --pr 1234 --follow
```

Use the same pattern with `team` on a Linux team controller. This keeps the
administrator token in controller-owned storage. Laptop/tunnel access requires
an explicitly provisioned protected client credential and URL; do not copy the
administrator token into the build-agent account.

## Slurm installation

1. SSH to the permitted controller/login host. Record its exact hostname. Install
   Java, tmux, Slurm client tools, and the other prerequisites. Select fresh shared
   storage visible at identical paths from the controller and compute nodes.
2. Copy `setup_examples/setup_slurm.sh` to a protected local file. Select the cluster profile,
   root, Java, GitHub inputs and scheduler account/QoS. Keep resource defaults in
   the profile rather than duplicating them in the local file.

   | Profile | Operator inputs |
   | --- | --- |
   | `stellar_cpu` | Fresh root, permitted QoS, optional account; profile has Java/root defaults |
   | `perlmutter_gpu` | Fresh shared root, Java, project account; profile supplies GPU constraint/QoS |
   | `stellarai_gpu` | Fresh shared root, Java, permitted GPU QoS and optional account |

3. Install the checksum-verified pinned Jenkins WAR at `GKEYLL_CI_ROOT/jenkins.war`.
4. Run on the controller host:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh slurm setup --config /protected/setup_slurm.sh --dry-run
   ./ci/jenkins/gkeyll-ci.sh slurm setup --config /protected/setup_slurm.sh
   ```

   Setup uses the existing tmux launcher. Follow any restart instructions and
   rerun with the same file. Setup submits no scheduler allocations.
5. Verify, then explicitly request work:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh slurm setup --check
   ./ci/jenkins/gkeyll-ci.sh slurm run --pr 1234 --follow
   ```

6. Optional laptop access uses an SSH tunnel to the recorded controller host.
   The laptop's forwarded port is independent of the controller port. Use the
   CLI's URL/authentication-file overrides for laptop access. The cache-query URL
   must remain reachable from the Jenkins agent.

See the [Slurm guide](README.slurm_cluster.md) for payloads and site operations.

## Team installation

1. Install the controller service with a fresh home and loopback listener.
   Prepare a separate low-privilege agent OS account, SSH service, Java, toolchain,
   and writable working/CI directories. Setup does not create OS accounts.
   The shipped example uses another account on the same workstation via SSH
   to `127.0.0.1`. For an agent on a different machine, its loopback address is
   a different network endpoint. First provision a persistent reverse tunnel
   from the controller, for example:

   ```sh
   ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
     -R 127.0.0.1:18082:127.0.0.1:8082 gkeyll-agent@agent.example.edu
   ```

   Use the verified host key and configured SSH identity. Keep the tunnel alive
   with the site's service mechanism, and set `CI_JENKINS_LOCAL_URL` to
   `http://127.0.0.1:18082` in the team configuration. This gives the remote agent
   access to the controller's loopback listener without a public Jenkins port.
   Verify the tunnel before setup; the helper does not provision SSH services
   or tunnels.

2. Establish SSH access and independently verify the host-key fingerprint.
   Provide the verified public host key as algorithm plus base64 key, and a
   protected private-key file. Supply a protected passphrase file if needed.
3. Copy and edit `setup_examples/setup_team.sh`: controller paths, agent host/user/port,
   SSH files, remote Java, directories, machine scripts, and scan interval. Keep
   the agent working directory outside the CI root; the default is a sibling
   directory.
   Ensure controller ownership and permissions on input files.
4. Run as the controller OS account:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh team setup --config /protected/setup_team.sh --dry-run
   ./ci/jenkins/gkeyll-ci.sh team setup --config /protected/setup_team.sh
   ```

5. Start the installed service when requested, rerun setup, and follow any plugin
   restart instructions. The controller has zero executors; the SSH agent defaults
   to one. Setup never copies the administrator token to the agent.
6. Check the installation:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh team setup --check
   ```

Periodic discovery defaults to 15 minutes and starts only after verification.
It discovers `main` and origin/fork PRs targeting `main`; later scans can schedule
normal builds. `team scan` requests an explicit scan. No webhook receiver is
needed. Optional browser access uses the existing SSH tunnel model.

## Updates, interrupted setup, and recovery

A successful setup remembers the configuration path. Edit that file, then use
`setup --dry-run`, `setup`, and `setup --check`. Ordinary commands use the last
applied settings; explicit shell connection overrides do not persist changes.

Rerun interrupted first setup with the same `--config`. Exit 3 requests service
start/restart; exit 4 means active work blocks an update. Do not clear Jenkins
home to resolve an error. Updates preserve job history and caches and create
protected configuration backups; they are not transactional rollbacks.
If a disconnected client's configurator is still running, another setup returns
busy. Wait for it to finish, then rerun; do not delete its persistent lock file.

Replace PAT/SSH input files securely and rerun setup to update stored credentials.
Ordinary reruns never reset administrator passwords or rotate administrator
tokens. Restore missing established administrator authentication from a protected
backup; setup refuses to recreate it. Back up Jenkins secrets alongside encrypted
credential configuration. Restrict backups to administrators.

## Maintainer reference

The advanced `GKEYLL_CI_TRUSTED_REF` setting defaults to `main`; setup synchronizes
job SCM and trusted helper sources. It accepts a branch or full SHA and requires
administrative setup authority. It is not a build parameter. The retired
team-specific spelling is rejected. Anyone controlling Jenkins home or holding
Jenkins administrative credentials already controls this setting.

## Verification

Run local configuration tests with:

```sh
python3 -m unittest discover -s ci/jenkins -p test_jenkins_setup.py
python3 -m unittest discover -s ci/jenkins -p test_slurm_config.py
python3 -m unittest discover -s ci/jenkins -p test_process_guard.py
```

`test_jenkins_setup_live.py` is opt-in. It requires a dedicated temporary home
under `/tmp/gkeyll-setup-integration-*`, a running pinned controller with installed
plugins, and a protected configuration selected by `GKEYLL_TEST_JENKINS_CONFIG`.
It tests authentication, setup/check, parameters, theme, token stability, busy
refusal, and history with a short sleep-only Pipeline. Never select a production
controller. The fixture does not execute Gkeyll numerical code.

Deployment validation still requires Linux service, live Slurm, and real SSH-agent
smoke tests on their respective hosts. Local profile tests or disabled multibranch
fixture checks do not establish deployment compatibility.

Implementation verification completed locally: 36 setup configuration tests,
13 Slurm configuration tests, 12 Slurm runtime tests, 21 cache-manager tests,
2 GitHub-report tests, the baseline-cache shell test, and 20 live tests against
a disposable Jenkins 2.580.3/Java 21 controller. Fresh bootstrap, locked plugin
installation/restart, and disabled team source/filter/bootstrap configuration
were also exercised. No numerical tests were submitted by setup. The existing
personal controller was not used. Linux services, live Slurm allocations, and
actual SSH-agent deployment remain unverified on this macOS development host.

Review regression verification also exercised maintenance across an actual
plugin restart, rejected missing/revoked established administrator authentication,
removed deliberately duplicated job properties, and ran the real Jenkinsfile
property block without numerical tests or false configuration-drift reports.

The second review regression suite verifies Pipeline build URLs and cache
initialization with separate canonical/agent URLs, explicit user permission
entries, reserved identities and managed paths, hard-link aliases, bootstrap
refresh after authentication-file relocation, and theme/URL configuration backups.

The third review regression suite checks workspace separation from Jenkins data
and protected files (including symlink targets), team CLI parent/build routing,
Git ref syntax, revoked cache-reader tokens without repair during inspection,
and maintenance ownership when a build arrives during setup preflight.

Further review checks protect the agent host-key file from workspace cleanup,
verify the live-test controller's actual home and installation identity before
any mutations, and cover indexing during preflight and after folder disabling.
Controller-side exclusion is also tested across a client HTTP timeout, with a
second apply refused while the first continues, and lock release after failure.

Process cleanup verification covers 24 disposable-process cases on macOS,
including detached descendants, killed batch runners, Slurm payload wrappers,
and cleanup-error propagation. A real sandboxed Pipeline was also completed and
aborted without leaving its fixture children. Linux subreaping and remote MPI
cleanup still require validation on their target hosts.
