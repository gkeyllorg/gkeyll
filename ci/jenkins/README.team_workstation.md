# Gkeyll CI on a team workstation

Team CI automatically discovers `main` and PRs targeting `main`. Each PR gets a
Jenkins child job named `PR-NUMBER`; the `main` child also accepts explicit
comparisons. Each team installation tests eligible PRs independently. Adding
more workstations adds independent CI capacity, not a shared work queue.

## Installation

Follow the [shared setup guide](README.setup.md) and its
[team installation steps](README.setup.md#team-installation). Use a separate,
low-privilege SSH agent account for builds. Setup configures the controller,
agent connection, and PR discovery without Jenkins browser configuration.
Discovery can schedule builds as soon as setup enables the job.

Start without an App key and inspect reports locally. To add
`Gkeyll / team / RUNNER` Checks later, follow
[enable GitHub reporting](README.setup.md#enable-github-reporting-later).
The setup update preserves the agent, jobs, history, and caches. Each workstation
needs a unique runner ID and may use a shared or individual App.

## Automatic PR jobs

Run commands from the repository root on the controller host. To request a fresh
scan:

```sh
./ci/jenkins/gkeyll-ci.sh team scan
```

In Jenkins, open the multibranch job `gkeyll-ci-team-workstation` (or your chosen
name), then the relevant `PR-NUMBER` child. Build numbers belong to each child
job, so build 1 in `PR-1234` is different from build 1 in `main`.

The CLI defaults to the `main` child. Set `JENKINS_JOB` when inspecting an
automatic PR job; replace the job name and numbers with your own:

```sh
JENKINS_JOB=gkeyll-ci-team-workstation/PR-1234 \
  ./ci/jenkins/gkeyll-ci.sh team active
JENKINS_JOB=gkeyll-ci-team-workstation/PR-1234 \
  ./ci/jenkins/gkeyll-ci.sh team info --build 1
JENKINS_JOB=gkeyll-ci-team-workstation/PR-1234 \
  ./ci/jenkins/gkeyll-ci.sh team artifact --build 1 --fetch
```

Use the same job selection for `follow`, `status`, or `abort`. The `scan` command
addresses the parent multibranch job through `JENKINS_ROOT_JOB` and also queues
its managed `-acknowledgments` polling job. That job logs which reruns it schedules.

To acknowledge expected numerical differences without Jenkins access, publish a
list with `gkeyll-ci.sh ok2fail --pr 1234 --ok2fail accepted-tests.txt`. The polling
job uses the configured scan interval, checks revision-matched authorized lists,
and queues another PR build when the effective list changes. A running build
keeps its original input. Unchanged lists do not cause repeated reruns. Scans wait
for an available agent; rate-limited scans retain their state and retry later.
See the shared [acknowledgment workflow](README.md#numerical-regression-differences)
for authorization, precedence, and the structured-comment format.

`GKEYLL_CI_SETUP_SCAN_MINUTES` defaults to 15. Supported values are 1, 2, 3, 4,
5, 6, 10, 12, 15, 20, 30, 60, 120, 180, 240, 360, 480, 720, and 1440 minutes.
These divide an hour or a day evenly; setup rejects other values rather than
rounding the polling interval. Manual `team scan` requests do not wait for the timer.

## Request an explicit comparison

Explicit runs use the `main` child by default. To select a PR:

```sh
./ci/jenkins/gkeyll-ci.sh team run --pr 1234 --follow
```

Alternatively, select both revisions:

```sh
./ci/jenkins/gkeyll-ci.sh team run \
  --candidate-ref feature/new-solver --baseline-ref main --follow
```

References accept branch names or full 40-character commit SHAs. Supply both
references together; do not combine them with `--pr`. Clear any `JENKINS_JOB`
override from an earlier automatic-job inspection before using these examples.
The Jenkins browser offers the same parameters under the `main` child's
**Build with Parameters** page. Select a local file in
`GKEYLL_CI_OK2FAIL_FILE`, or add `--ok2fail accepted-tests.txt` to the CLI command,
to override comments for one build. An uploaded empty file acknowledges nothing.

`run` prints a queue ID; `--follow` waits for a build number and streams the
console. Ctrl-C stops following without aborting the build. After the run,
replace `42` with its build number:

```sh
./ci/jenkins/gkeyll-ci.sh team info --build 42
./ci/jenkins/gkeyll-ci.sh team artifact --build 42 --fetch
```

Open `gkeyll-ci-build-42/ci-report.md`. Add `--only ci-report.md` to download just
the report. Each download requires a new destination; use `--output-dir DIR`
when fetching identically numbered builds from different child jobs. The report
uses the same [advisory comparisons](README.md#advisory-comparisons) as personal
and cluster CI. Baseline observations are reused from the shared local cache;
concurrent builds archive their own copies before releasing that cache. Complete
comparison details are in `ci-report-details.md`.

To cancel a running build, use `team abort --build NUMBER`; for queued work,
use `team abort --queue ID`. Make sure the selected child job matches the build.

## Remote access

The controller listens on loopback. For browser access from another computer,
establish an SSH tunnel to the controller host. With the template's port 8082:

```sh
ssh -N -L 8082:127.0.0.1:8082 your-account@controller-host
```

Then open `http://127.0.0.1:8082` locally. Substitute your configured port if it
differs. You can run CLI commands in an SSH session on the controller using its
saved setup configuration. To run the CLI from your laptop instead, supply
`JENKINS_URL` pointing to the tunnel and `JENKINS_CLI_AUTH_FILE` pointing to a
protected local Jenkins credential file, along with any custom job name.

## Execution and reporting permissions

Candidate code runs as the agent account. Keep personal SSH keys, Jenkins home,
and unrelated credentials inaccessible to that account.

Production PR jobs load the reviewed CI workflow from `main`, then fetch the
candidate separately. The PR does not supply its own controlling Pipeline.
A PR that edits a Jenkinsfile is therefore tested by the current production
workflow. The regression checker also comes from the trusted CI revision.

Adding a workstation does not change repository merge requirements.
Administrators choose which Checks and publishing Apps are required after
verification. See [App administration](README.setup.md#administer-the-optional-app)
for shared keys and official team Checks.

## Troubleshooting

If a PR child does not appear, run `team scan` and inspect the indexing log in
the parent Jenkins job. Confirm that the PR targets `main` and that
`ci/jenkins/.team-workstation-marker` exists in the revision.

For a failed build, start with the selected child's `info` output and
`ci-report.md`. Commit-selection artifacts identify the tested candidate,
baseline, and trusted CI revision. If several PRs are waiting, inspect the
Jenkins queue and agent availability.

CI rejects a candidate that does not contain its baseline before building.
Update the candidate and rerun. For intentional historical comparisons, explicit
runs accept `--allow-behind-candidate`; the report records this choice.

Public discovery and anonymous PR/ancestry lookups can hit GitHub rate limits.
Follow the reported retry/reset time. Local installations require no App
credential; App-enabled pipelines authenticate their PR/ancestry reads, while
discovery remains anonymous.

For expected numerical changes, follow the shared
[numerical regression differences policy](README.md#numerical-regression-differences).
For controller or credential changes, edit the protected setup configuration and
rerun setup while idle, as described in the shared guide.
