# Gkeyll CI on a personal computer

Personal CI runs only the PRs or candidate/baseline comparisons you request. It
uses your local Jenkins installation to compile the code, run tests, and retain
reports. It does not scan for PRs automatically.

## Installation

Follow the [shared setup guide](README.setup.md), then its
[personal installation steps](README.setup.md#personal-installation). The guide
covers macOS/Linux prerequisites and service settings. Use a fresh Jenkins home
for a first installation; update an installation created by the setup helper in
place. Jenkins browser configuration is not required.

Start without an App key. You can later [enable GitHub reporting](README.setup.md#enable-github-reporting-later)
by adding a shared or individual App key and rerunning setup while idle. This
preserves jobs, history, caches, and runner identity.

## Run a comparison

Run commands from the repository root. To test a PR against its target branch:

```sh
./ci/jenkins/gkeyll-ci.sh personal run --pr 1234 --follow
```

Alternatively, select a candidate and baseline explicitly:

```sh
./ci/jenkins/gkeyll-ci.sh personal run \
  --candidate-ref feature/new-solver --baseline-ref main --follow
```

Replace example PR numbers and branch names with your own. Each reference accepts
a branch name or full 40-character commit SHA. Supply both references together;
do not combine them with `--pr`.

`run` prints a queue ID. With `--follow`, it waits for the build to start, prints
the build number, streams the console, and returns the final result. Ctrl-C
stops following without aborting the build. Omit `--follow` to submit and return
immediately.

In the Jenkins browser, open `gkeyll-ci-personal` (or your configured job name),
choose **Build with Parameters**, and enter either `CANDIDATE_PR` or both
`CANDIDATE_REF` and `BASELINE_REF`. Optionally select a local acknowledgment file
in `GKEYLL_CI_OK2FAIL_FILE`. From the CLI, add `--ok2fail accepted-tests.txt`.
Omitting the file enables GitHub comment lookup; uploading an empty file explicitly
acknowledges nothing. See the shared [acknowledgment workflow](README.md#numerical-regression-differences).

## Inspect results and cancel work

Replace `42` with the build number from your run:

```sh
./ci/jenkins/gkeyll-ci.sh personal active
./ci/jenkins/gkeyll-ci.sh personal info --build 42
./ci/jenkins/gkeyll-ci.sh personal artifact --build 42 --fetch
```

Open `gkeyll-ci-build-42/ci-report.md` for the summary. Add `--only ci-report.md`
to fetch just that file. Reports include test results, finalization failures, and the shared
[advisory comparisons](README.md#advisory-comparisons). Baseline observations are
saved once when the baseline cache is built; later candidates reuse them. Download
`ci-report-details.md` and the observation artifacts for complete diagnostics.
Logs and regression artifacts help diagnose failures. Jenkins retains
archived reports according to its build-retention settings. The workspace remains
available until the next checkout.

If App reporting is enabled, the commit or PR also receives a
`Gkeyll / personal / RUNNER` Check. Each machine needs a unique runner ID, even
when several machines share an App.

To reconnect to a running console, use `personal follow --build 42`. To stop
that build:

```sh
./ci/jenkins/gkeyll-ci.sh personal abort --build 42
```

For work that has not started, use `abort --queue ID` with its queue ID instead.

## Troubleshooting

Start with `personal info --build NUMBER` and the archived report. If the CLI
cannot connect, confirm that Jenkins is running and that the configured CLI
authentication file is owned by the controller's OS account with mode 600.
Successful setup saves the connection settings; use `JENKINS_CLI_AUTH_FILE` only
when deliberately selecting a different protected credential file.

CI checks that the candidate contains the baseline commit before building.
Update the candidate with its baseline and rerun. Use
`--allow-behind-candidate` only for an intentional historical comparison; the
report records that override.

Local reporting still needs internet access. If a required GitHub PR/ancestry
lookup is rate-limited, follow the reported retry/reset time. CI does not skip
the check. GitHub publication failures leave the local results available.

For expected numerical changes, follow the shared
[numerical regression differences policy](README.md#numerical-regression-differences).
It explains acknowledgments, candidate-only tests, and new diagnostic files.
