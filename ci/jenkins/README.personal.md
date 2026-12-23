# Gkeyll CI on a personal computer

Use personal CI to test a PR, branch, or commit on your computer. Builds start
when you request them.

## Installation

For a first installation, read the [setup prerequisites](README.setup.md#prerequisites-and-platform-differences)
and follow the [personal installation steps](README.setup.md#personal-installation).
For an existing managed installation, use [update a managed installation](README.setup.md#update-a-managed-installation).
Neither requires an App key; you can [enable GitHub reporting later](README.setup.md#enable-github-reporting-later).

## Run Jenkins only when needed on macOS

Homebrew's `brew services start jenkins-lts` keeps the Jenkins controller running
and registers it to start again at login, even when no CI build is active. For
occasional personal CI, stop that service once with
`brew services stop jenkins-lts`. This also removes its login registration.

Before submitting a build, start Jenkins for the current session without login
registration:

```sh
brew services run jenkins-lts
./ci/jenkins/gkeyll-ci.sh personal active
```

Wait until `personal active` can connect before submitting a build. After all
queued and running builds finish and you have inspected the results, stop the
controller:

```sh
./ci/jenkins/gkeyll-ci.sh personal active
brew services stop jenkins-lts
```

Do not stop Jenkins while a build is queued or running. Start it again with
`brew services run jenkins-lts` whenever you need CI or retained results.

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
`CANDIDATE_REF` and `BASELINE_REF`.

For expected numerical or output layout changes, follow the shared
[acknowledgment workflow](README.md#regression-differences). To supply a list for
one build, add `--ok2fail accepted-tests.txt` to the CLI command or select a local
file in **GKEYLL_CI_OK2FAIL_FILE** in Jenkins. Without a file, CI looks for matching
GitHub comments; an empty upload acknowledges nothing.

## Inspect results and cancel work

Replace `42` with the build number from your run:

```sh
./ci/jenkins/gkeyll-ci.sh personal active
./ci/jenkins/gkeyll-ci.sh personal recent --limit 5
./ci/jenkins/gkeyll-ci.sh personal info --build 42
./ci/jenkins/gkeyll-ci.sh personal artifact --build 42 --fetch
```

Open `gkeyll-ci-build-42/ci-report.md` and start with the failed stage or test.
Add `--only ci-report.md` to fetch just that file, or `--output-dir DIR` to use
a new download destination. See [inspect a result](README.md#inspect-a-result)
for which artifacts to open next. In Jenkins, open the build's **Console Output**
or **Artifacts**. With App reporting enabled, you can also open the commit or
PR's `Gkeyll / personal / RUNNER` Check.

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

To change installation settings, edit the protected setup file and rerun setup
while idle; use the [managed update steps](README.setup.md#update-a-managed-installation).
