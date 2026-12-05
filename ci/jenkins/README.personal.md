# Gkeyll Jenkins CI on a Personal Computer

This private CI lets the computer owner explicitly test a Gkeyll PR or
candidate/baseline comparison. It does not poll GitHub or execute unselected
contributor code.

# Installation

Follow the [terminal setup guide](README.setup.md#personal-installation), including
its macOS/Linux service and toolchain differences. For a first installation use a fresh Jenkins
home; update an existing helper-managed installation in place. Setup configures the administrator, plugins, credentials, node, environment,
job parameters, and theme without Jenkins browser configuration.

Each build publishes a GitHub Check named `Gkeyll / personal / RUNNER`.
Use your own App and a unique runner ID; other machines using the same App
can report concurrently. Reports include finalization failures as well as build
and test results. The workspace remains available until the next checkout;
archived reports remain available according to Jenkins retention settings.
See the shared guide for key rotation and updates.

# Launching CI jobs

## CLI launch

```sh
./ci/jenkins/gkeyll-ci.sh personal run --pr 1234 --follow
./ci/jenkins/gkeyll-ci.sh personal run --candidate-ref feature/new-solver --baseline-ref main
./ci/jenkins/gkeyll-ci.sh personal active
./ci/jenkins/gkeyll-ci.sh personal info --build 42
./ci/jenkins/gkeyll-ci.sh personal artifact --build 42 --fetch --only ci-regression-summary.txt
./ci/jenkins/gkeyll-ci.sh personal abort --build 42
```

Set `JENKINS_CLI_AUTH_FILE` only to use a credential file at a different path.

## Browser launch

Open `gkeyll-ci-personal`, select **Build with Parameters**, and set either a
PR number or both candidate and baseline references.

# Troubleshooting

## Jenkins API and builds

Confirm the Jenkins CLI authentication file is user-owned and mode 600, Jenkins is running, and the
user can read/build `gkeyll-ci-personal`. `follow` and `status` accept queue or
build IDs; `abort --queue` cancels waiting work and `abort --build` stops it.
CI rejects a candidate that does not contain its baseline before building. Use
`--allow-behind-candidate` only for an intentional historical comparison.

## Numerical regression differences

Expected numerical changes require a reviewed, new or updated entry in
`ci/jenkins/expected_regression_diffs.txt`; unlisted differences fail CI.
Entries unchanged from the baseline are inert, so stale entries may safely be
removed in any later PR. Update the reason on a baseline entry to acknowledge
a new intentional change for that same test.
