# Gkeyll Jenkins CI on a Team Workstation

This CI automatically discovers `main` and pull requests targeting `main`.
Each PR is built in its own multibranch child job, but no PR supplies the
Pipeline that controls the build: Jenkins runs a small controller-owned
bootstrap, which checks out reviewed `main` and loads the workflow from that
separate checkout. The workflow then separately fetches the PR candidate and
its baseline.

Candidate code is still arbitrary code under test. Run the Jenkins agent as a
dedicated, low-privilege account or in an isolated environment, with no
personal SSH keys, Jenkins home access, or unrelated credentials.

# Installation

Follow the [terminal setup guide](README.setup.md#team-installation) with a fresh
controller and a separate SSH agent account. Setup generates the controller-owned
bootstrap and configures discovery; no Jenkins browser configuration is needed.

# Launching CI jobs

## CLI launch

PR scans create `PR-<number>` jobs automatically for PRs targeting `main`.
Use the CLI to inspect that work or to start an explicit run through the
trusted `main` child:

```sh
./ci/jenkins/gkeyll-ci.sh team scan
./ci/jenkins/gkeyll-ci.sh team run --pr 1234 --follow
./ci/jenkins/gkeyll-ci.sh team run --candidate-ref feature/new-solver --baseline-ref main --follow
./ci/jenkins/gkeyll-ci.sh team active
./ci/jenkins/gkeyll-ci.sh team info --build 42
./ci/jenkins/gkeyll-ci.sh team artifact --build 42 --fetch --only ci-regression-summary.txt
./ci/jenkins/gkeyll-ci.sh team abort --build 42
```

`--candidate-ref` and `--baseline-ref` each accept a safe branch name or a
full 40-character commit SHA. Supply both together; do not combine either with
`--pr`. The browser offers the same parameters on the `main` child. Set
`JENKINS_CLI_AUTH_FILE` only when using a non-default CLI credential path.

The CLI defaults to the private `http://127.0.0.1:8082` controller URL when
run on the team workstation. An administrator using the SSH tunnel above may
run it locally with `JENKINS_URL=http://127.0.0.1:8082` and a local API-token
file instead.

## Browser launch

Open the multibranch job. PR child jobs show automatic builds; use the `main`
child's **Build with Parameters** page for explicit PR or candidate/baseline
comparisons.

# Troubleshooting

## Candidate freshness

The automatic PR jobs and explicit comparisons resolve both references to
commits and reject a candidate that does not contain its baseline before any
expensive build work. Update the candidate with its baseline before rerunning.
For an intentional historical comparison through the trusted `main` child, use
`--allow-behind-candidate` or enable `ALLOW_BEHIND_CANDIDATE` in **Build with
Parameters**; the artifact and GitHub report record the override.

## Jenkins API and builds

If a PR child does not appear, run `team scan` and inspect the multibranch
indexing log. Confirm that `ci/jenkins/.team-workstation-marker` exists in the
revision, the GitHub source discovers pull requests, and the PR targets `main`.

For a build failure, inspect `ci-trusted-ci-commit.txt`,
`ci-candidate-commit.txt`, and `ci-baseline-commit.txt` artifacts first. A
missing trusted-CI artifact indicates a bootstrap/checkout problem; an
invalid selector or missing status credential fails before candidate testing.
Review agent capacity and Jenkins queue state when several PRs are active.

GitHub branch protection requiring
`continuous-integration/jenkins/team-workstation` is recommended when this
workstation becomes an active merge gate. It is intentionally not required for
the present infrastructure setup.

Production PR jobs execute only the merged `main` versions of
`jenkinsfile.team_workstation` and `jenkinsfile.personal`. A PR changing either
file is tested by the current production workflow, not its own modified one.

For CI maintenance configuration, see the shared setup guide.

## Numerical regression differences

Expected numerical changes require a reviewed, new or updated entry in
`ci/jenkins/expected_regression_diffs.txt`; unlisted differences fail CI.
Entries unchanged from the baseline are inert, so stale entries may safely be
removed in any later PR. Update the reason on a baseline entry to acknowledge
a new intentional change for that same test.
