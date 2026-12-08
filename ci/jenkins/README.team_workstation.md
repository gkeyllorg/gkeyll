# Gkeyll CI on a team workstation

Team CI automatically discovers `main` and PRs targeting `main`. Each PR gets a
Jenkins child job named `PR-NUMBER`; the `main` child also accepts explicit
comparisons. Each team installation tests eligible PRs independently. Adding
more workstations adds independent CI capacity, not a shared work queue.

## Installation

Read the [setup prerequisites](README.setup.md#prerequisites-and-platform-differences)
and follow the [team installation steps](README.setup.md#team-installation).
Use a separate, low-privilege SSH agent account for builds. Discovery can schedule
builds as soon as setup enables the job.

For an existing installation, follow [update a managed installation](README.setup.md#update-a-managed-installation).
An App key is optional; use [enable GitHub reporting](README.setup.md#enable-github-reporting-later)
when you want Checks published to GitHub.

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

Use the same job selection for `follow`, `status`, or `abort`. To view the parent
job's scan and acknowledgment-polling logs, open it in Jenkins; the polling job
has the same name with an `-acknowledgments` suffix.

To acknowledge expected numerical differences without Jenkins access, publish a
list using the shared [acknowledgment workflow](README.md#numerical-regression-differences).
Team CI queues a new PR build when the effective list changes; a running build
keeps its original list. Use `team scan` to request discovery and acknowledgment
polling immediately. If no rerun appears, check agent availability and the
polling job's log for rate-limit or authorization errors.

To change the default 15-minute scan interval, set `GKEYLL_CI_SETUP_SCAN_MINUTES`
in the protected setup file and rerun setup while idle. Choose minutes that
divide 60, or whole hours that divide 24; for example, 10, 30, 60, or 120 minutes.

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
when fetching identically numbered builds from different child jobs. Follow
[inspect a result](README.md#inspect-a-result) to choose diagnostic files. In
Jenkins, open the selected child's build and its **Console Output** or
**Artifacts**. With App reporting enabled, open the PR's `Gkeyll / team / RUNNER`
Check for that build.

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

## Troubleshooting

If a PR child does not appear, run `team scan` and inspect the indexing log in
the parent Jenkins job. Confirm that the PR targets `main` and that
`ci/jenkins/.team-workstation-marker` exists in the revision.

For a failed build, start with the selected child's `info` output and
`ci-report.md`. If several PRs are waiting, inspect the Jenkins queue and agent
availability. If a PR edits CI files, remember that production jobs still use
the installed workflow; candidate edits do not reconfigure Jenkins.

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
