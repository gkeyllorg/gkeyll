# Gkeyll Jenkins CI

Use Jenkins CI to build and test a candidate revision against a baseline. The
candidate is the PR, branch, or commit you want to test; the baseline is the
revision whose regression results it is compared with. For a PR, CI selects its
target branch as the baseline. For a branch or commit, you supply both references.

Each installation runs independently and retains its reports in Jenkins. You can
set up and use CI without a GitHub App. Adding App credentials later also
publishes the reports as GitHub Checks, without reinstalling Jenkins. Local
reporting still requires internet access for source, dependencies, and repository
information.

## Choose an installation

| Platform | Use it for | Setup and operation |
| --- | --- | --- |
| Personal | Manually test selected PRs or revisions on your computer. | [Personal guide](README.personal.md) |
| Slurm | Run CPU or GPU tests through a cluster scheduler. | [Slurm guide](README.slurm_cluster.md) |
| Team | Automatically discover and test PRs targeting `main` on a shared workstation. | [Team guide](README.team_workstation.md) |

Start with the [shared setup guide](README.setup.md). It covers prerequisites,
macOS/Linux differences, and step-by-step installation for all three platforms.
A *controller* is the Jenkins service that manages jobs; an *agent* is where
build commands execute. Personal and Slurm setups use the controller host as
the Jenkins agent; Slurm test jobs execute on allocated compute nodes. Team
setups use a separate SSH agent account.

## Unified local command

Run commands from the root of your Gkeyll checkout. The wrapper selects the
appropriate client and reuses the configuration saved by successful setup.
Use `personal`, `slurm`, or `team` as the platform:

```sh
./ci/jenkins/gkeyll-ci.sh --help
./ci/jenkins/gkeyll-ci.sh personal run --pr 1234 --follow
```

Replace example PR and build numbers with your own. `run` first prints a queue
ID; `--follow` waits for a build number and streams its console output. Ctrl-C
stops following without cancelling the build. See each platform's guide for
candidate/baseline comparisons, Slurm profile selection, and team PR jobs.

### CI client

Once you know the build number, inspect its result and download its artifacts:

```sh
./ci/jenkins/gkeyll-ci.sh personal info --build 42
./ci/jenkins/gkeyll-ci.sh personal artifact --build 42 --fetch
```

To cancel work, use `abort --queue ID` for queued work or `abort --build NUMBER`
for a running build. Run `./ci/jenkins/gkeyll-ci.sh PLATFORM COMMAND --help` for
command-specific options. Shell environment overrides apply to the local client;
edit the protected setup configuration and rerun setup to change Jenkins's
persistent settings.

### Build details and artifacts

`info --build NUMBER` shows retained build metadata, the failure summary when
present, queryable regression failures, and the artifact list. `artifact --build
NUMBER` lists artifacts; adding `--fetch` downloads them into a new
`gkeyll-ci-build-NUMBER` directory. Open `ci-report.md` there for the report.
Use `--only PATH[,PATH...]` to fetch selected artifacts, or `--output-dir DIR`
to choose a new destination. Downloads retain the Jenkins-relative directory
hierarchy. You can also inspect the same reports through the Jenkins browser.

## Results in Jenkins and GitHub

The archived `ci-report.md` includes candidate/baseline SHAs, failures, regression
results, acknowledged differences, and advisory warning, timing, and test-inventory
comparisons. The console and report identify whether GitHub publication is enabled.
Personal, team, and Slurm installations use the same reporting rules.

If the setup configuration supplies an App ID and private-key path, CI also
publishes a Check named `Gkeyll / personal / RUNNER`, `Gkeyll / slurm / RUNNER`,
or `Gkeyll / team / RUNNER`. Open the commit or PR's Checks to read it. Each
build has its own Check; concurrent machines and reruns do not overwrite one
another. Reinstalling Jenkins does not reuse the previous installation's Checks.
These runs also
archive `ci-check-run.json`.

The recommended group arrangement is a shared organization-owned App with one
key per user, reusable on several machines. Individual Apps also work. Give
each installation a unique runner ID. Without App settings, publication and
credential binding are skipped, even if Jenkins retains an older credential.
Local runs cannot satisfy required GitHub Checks.

Publication failures warn and preserve local artifacts and the numerical result.
Required PR/ancestry reads can still fail on network errors or rate limits;
CI does not bypass them. Abrupt controller termination may prevent finalization.
CI no longer creates report comments or legacy commit statuses. Historical
comments remain. Administrators choose required Checks and Apps after verifying
them; personal runners are optional by default.

App keys stay in controller credentials. Only trusted API/reporting commands
receive short-lived tokens; candidate compilation and tests do not. Keys for
the same App have the same authority, regardless of runner names. See the
[App administration guide](README.setup.md#administer-the-optional-app) for
key distribution and official team Checks.

## Advisory comparisons

CI saves baseline observations when it creates the baseline cache, then compares
candidate observations against that snapshot. Cache hits do not rebuild or rerun
the baseline to produce reports. Baseline measurement dates and execution context
remain visible, rather than being replaced by the candidate's environment.

The report includes:

- New compiler warnings from matching completed build steps. Checkout roots,
  terminal colors, and shifted source locations do not make a warning new.
  Generated-code warnings remain visible.
- New runtime warnings, grouped by test or execution step. Repeated small-time-step
  warnings show occurrence counts and recorded value ranges. Warnings from newly
  selected tests have no baseline counterpart.
- Regression timing changes of at least **2× and 10 seconds**, in either direction,
  plus tests taking **at least 60 seconds** on either revision and the 20 slowest
  completed tests per revision. Times exclude compilation, output comparison, and
  scheduler waiting. Failed runs cannot appear as speedups.
- Added/removed selected tests, exclusions, skipped tests, and selected tests without
  completed results. Unit inventory covers executables, not their internal cases;
  regression inventory covers the suites actually selected by CI. Renames appear
  as additions/removals. Incomplete selection data is not evidence of removal.
- Measurement dates, compiler/configuration, CPU/GPU model, MPI, worker counts,
  allocation context, and runner information. Relative timing alerts require
  matching execution modes, rank decompositions, and compatible recorded context.

These are single-run observations, not statistical performance findings. System
load and cached measurements can affect timing. Advisory warnings do not change
CI's pass/fail result; actual compilation failures, crashes, timeouts, and numerical
failures retain their existing meaning. No extra benchmark repetitions are run.

Missing or incompatible data is labeled **comparison unavailable**, not interpreted
as zero warnings or improved performance. Older caches remain usable: retained
observation records can be exported, but missing measurements are not reconstructed
from the current machine or obtained by rerunning tests. A naturally rebuilt cache
collects the new data.

The GitHub Check and `ci-report.md` use bounded previews (at most 20 entries per
section). Download `ci-report-details.md` for complete comparison details,
`ci-candidate-observations.json` and `ci-baseline-observations.json` for the saved
measurements, and `ci-observation-logs/` for original step logs and records. These
artifacts also work without GitHub credentials. Thresholds are shared reporter
defaults, not additional Jenkins parameters.

## Candidate freshness

Before building, CI resolves both references to commit SHAs and requires the
candidate to contain the baseline commit. A behind candidate fails immediately,
before dependency builds or Slurm submission. Update the candidate with its
baseline before rerunning. For an intentional historical comparison, pass
`--allow-behind-candidate` (or enable `ALLOW_BEHIND_CANDIDATE` in Jenkins); the
CI report records that override.

## Numerical regression differences

CI always executes the selected tests. An acknowledgment can accept an expected
**numerical difference**, but cannot excuse a crash, timeout, compilation failure,
missing expected file, corrupt/nonfinite output, incompatible layout, or unit-test
failure. A test with both numerical and ineligible failures still fails. Unknown
comparison classifications also remain failures; update an older candidate to
include the current comparison tooling before acknowledging its differences.

Additional diagnostic files have no baseline yet: CI lists them without failing
the comparison. Existing baseline files must still be produced. A genuinely new
C regression is executed and reported as candidate-only until it exists in a
baseline; it must still compile, finish successfully, and write output.

### Supply a list for one build

Create a UTF-8 text file with one test per line and an optional reason:

```text
moments/rt_euler_sodshock # Expected difference from the revised numerical method
```

Use qualified names from the report, such as `moments/creg/rt_euler_sodshock` or
`moments/rt_euler_sodshock`. Unambiguous basenames also work. Wildcards are not
supported. Blank lines and lines beginning with `#` are ignored; the limit is
32 KiB. Replace the illustrative test and reason with your actual changes.

Upload it when submitting a build:

```sh
./ci/jenkins/gkeyll-ci.sh personal run --pr 1234 --ok2fail accepted-tests.txt
./ci/jenkins/gkeyll-ci.sh personal run --pr 1234 --ok2fail /absolute/path/accepted-tests.txt
./ci/jenkins/gkeyll-ci.sh personal run --pr 1234 --ok2fail
```

Use the same flag with `slurm`, `team`, or candidate/baseline selectors. An explicit
relative path resolves from your current directory. Bare `--ok2fail` reads
`ci/jenkins/expected_regression_diffs.txt` in the invoking checkout. That file is
local and ignored by Git; simply keeping it on disk does not activate it.

In Jenkins **Build with Parameters**, choose your local file in
**GKEYLL_CI_OK2FAIL_FILE**, alongside the candidate and baseline parameters. This
uploads the file from the computer running your browser; it is not a path on the
Jenkins agent. Both CLI and browser submissions freeze the uploaded contents.
An uploaded empty file explicitly acknowledges nothing. Missing or invalid
selected files are errors.

An explicit file replaces all comment-derived acknowledgments for that build.
Without a file, CI looks for matching GitHub comments.

### Share a list through GitHub

Install GitHub CLI and authenticate as yourself with `gh auth login`. To publish
or update your dedicated **Gkeyll CI acknowledgments** PR comment:

```sh
./ci/jenkins/gkeyll-ci.sh ok2fail --pr 1234 --ok2fail accepted-tests.txt
# Or use the local default file:
./ci/jenkins/gkeyll-ci.sh ok2fail --pr 1234 --ok2fail
```

This command needs neither Jenkins access nor an App key. It fills in the current
candidate and target-branch SHAs, validates the file, and prints the comment URL.
It updates your dedicated comment without editing Git history. Publishing an
empty file replaces your list with an empty list.

For a comparison outside a PR, repository writers can publish a commit-page comment:

```sh
./ci/jenkins/gkeyll-ci.sh ok2fail --commit COMMIT --baseline-ref main --ok2fail accepted-tests.txt
```

Users may also post the structured block manually in a PR conversation or on a
GitHub commit page. This is a **GitHub comment, not a Git commit message**:

````markdown
### Gkeyll CI acknowledgments

```gkeyll-ok2fail
version=1
candidate=0123456789abcdef0123456789abcdef01234567
baseline=abcdef0123456789abcdef0123456789abcdef01

moments/rt_euler_sodshock # Expected difference from the revised numerical method
```
````

Replace both illustrative SHAs with the exact full SHAs for the comparison.
Acknowledgments expire for a comparison if either revision changes; rerun
`ok2fail` to publish a list for the new pair.

Only the PR author or a repository writer can authorize a PR acknowledgment.
Commit-page acknowledgments require repository write access. The newest matching,
authorized PR list wins; commit comments are a fallback when no matching PR list
exists. Lists are not combined. An empty matching PR list overrides commit lists.
Deleting a comment can expose an older eligible list, so publish an empty list
when you explicitly want no acknowledgments.

Incomplete comment/permission lookups produce a prominent warning and CI proceeds
without unverifiable acknowledgments. In particular, installations without an
App may read public PR-author comments but cannot verify repository write access
for other authors. Explicit file inputs remain available without an App.

### Reruns and the historical record

Personal and Slurm users submit another build after publishing a comment. Team CI
polls for comment changes and queues a fresh build when the effective list changes.
If a build is already running, its frozen list and result remain unchanged; the
new build executes the tests again. An unchanged list does not repeatedly trigger
builds. A controller operator can request scanning with `gkeyll-ci.sh team scan`.
Polling waits for an available agent and respects GitHub rate limits.

Each run archives `ci-ok2fail.json`, `ci-ok2fail-input.txt`, and
`ci-ok2fail-effective.txt`, including both SHAs, reasons, source and comment
provenance. The local report and optional GitHub Check distinguish actual passes,
acknowledged differences, ineligible failures, and unmatched/unused entries.
Reports link the selected comment; later edits do not rewrite historical reports.

The checker comes from the trusted CI revision, recorded in
`ci-trusted-checker-commit.txt`. CI runs it with the baseline executable using `-S`.
It never reads an acknowledgment list from the candidate or baseline checkout.

## Persistent regression data

Every Jenkins controller requires a writable, agent-visible `GKEYLL_CI_ROOT`.
A complete baseline lives at
`$GKEYLL_CI_ROOT/baseline-cache/<platform>/<baseline-sha>/` and is reused
until the resolved baseline SHA changes. Slurm profiles also require a matching
configuration fingerprint, including the trusted CI revision; a mismatch triggers
a rebuild once existing users finish. A failed or incomplete baseline build
is removed after diagnostics are collected. A later candidate failure leaves
a valid baseline intact. The latest candidate attempt, including its source,
build, and results, stays at
`$GKEYLL_CI_ROOT/candidate-cache/<platform>/<build-tag>/<candidate-sha>/`
until the next run starts. Every run rebuilds the candidate, including when
its SHA is unchanged. Within each build tree, `gkeyll/` is the source checkout
and `gkylsoft/` contains the install and regression results. Baseline
`ci-observations.json` and its `ci-observations/` logs are retained alongside them.
Every build archives its own copies before releasing its cache references.

At startup, `cache_manager.py` removes inactive prior candidates and, on
Slurm profiles, inactive build-tag workspaces. It preserves trees used
by a running Jenkins build or surviving Slurm job. Concurrent runs can
temporarily leave multiple candidate and baseline trees. When their cleanup
stages finish, the candidate from the most recently started run remains,
regardless of which run finished last. A newly started run removes that
completed candidate; at most one completed candidate and one valid baseline
remain after all runs finish. The cleanup uses a
filesystem lock and queries Jenkins and Slurm before deleting an old tree.
If either required query fails, CI stops cleanup and preserves the files.
`cache-runs/` stores small ownership records and `cache-control/` contains
reviewed cache scripts for each run. Jenkins still archives summaries and
small diagnostics and retains its configured build history separately.

Setup provisions a restricted Jenkins identity for cache activity checks and
sets `CI_JENKINS_READ_AUTH_FILE` to its protected authentication file. Team agents
receive their own accessible copy; do not substitute the administrator's CLI
credentials. If Jenkins or Slurm activity cannot be checked, cleanup preserves
the files and fails rather than deleting potentially active work.

On clusters, use shared storage with cross-process `flock` support. Cache
namespaces are `personal`, `team-workstation`, or the selected Slurm profile's
namespace. Different toolchains need distinct namespaces. Fresh installations
need a new CI root; updates through the setup helper preserve existing caches.

## Regression worker budget

`gkeyll runregression run --jobs N` uses a worker pool for C compilation and
test execution. Each finished job releases its slots immediately so the next
test can start without waiting for a whole batch. Compilation finishes before
execution starts, with each compiler invocation limited to `make -j1`.

Serial tests use one slot; `--parallel` tests reserve one slot per MPI rank.
For example, `--parallel --jobs 12` can launch a four-rank test and an eight-rank
test concurrently, or three four-rank tests.
A test requiring more ranks than the budget runs alone. The default remains
`--jobs 1`; `--jobs 0` detects the available CPU count.

Worker slots only account for concurrency within one runregression invocation.
They do not assign CPU IDs or reserve physical cores, and separate invocations
have independent budgets. The MPI launcher controls CPU and GPU placement;
GPU jobs share the available devices. Set the budget to fit your allocation,
and configure the launcher for concurrent tests as described below.

### Concurrent MPI tests and placement

Configure launcher options with `runregression configure --mpi-args`; these
options apply to each MPI launch. Keep your existing source, prefix, results
subdirectory, and other configuration options when configuring your suite.

For Open MPI, independent `mpirun` launches can bind ranks to the same cores.
For concurrent tests on a shared CPU allocation, disabling binding lets the
operating system schedule ranks across the available CPUs:

```sh
gkeyll runregression configure --source-dir /path/to/gkeyll \
  --mpiexec /path/to/openmpi/bin/mpirun --mpi-args="--bind-to none"
gkeyll runregression run --parallel --jobs 12 check
```

`--bind-to none` does not give tests exclusive cores. Guaranteed disjoint core
placement requires a resource manager or launcher wrapper that assigns separate
CPU sets to concurrent tests; runregression does not allocate those sets.
See the [Open MPI launcher documentation](https://docs.open-mpi.org/en/v5.0.10/man-openmpi/man1/mpirun.1.html).

For Slurm, use `--exact` when launching concurrent steps inside an existing job
allocation. By default, a step can consume all non-GRES resources on its nodes,
causing another step to wait even when its rank count fits the worker budget.
`--exact` limits each step to its requested resources:

```sh
gkeyll runregression configure --source-dir /path/to/gkeyll \
  --mpiexec /path/to/srun --mpi-args="--exact"
# Run inside a Slurm allocation with sufficient resources for these ranks.
gkeyll runregression run --parallel --jobs 12 check
```

Slurm placement still depends on the allocation, site configuration, and other
resource requests, including CPUs per task, node count, and GPUs. `--exact`
does not guarantee that every step can start immediately. See the
[Slurm srun documentation](https://slurm.schedmd.com/srun.html).

`--timeout` measures the whole launcher invocation, including startup and time
spent waiting for a Slurm step allocation. Waiting for runregression's own worker
slots occurs before this timer starts.

Use `--parallel --jobs 1` to serialize MPI tests when concurrent placement is
unsuitable. Each test still launches its full manifest-defined MPI rank count;
`--jobs 1` does not reduce it to one rank. This prevents overlap between tests
within that invocation only.

## Process cleanup

Personal and team builds and regressions run under the trusted
`process_guard.py` supervisor. Slurm agent builds and batch payloads use the same
helper; allocation cancellation remains the authority for remote Slurm tasks.
Python 3 must be available on batch nodes before a site payload loads modules.

The supervisor cleans descendants after success, failure, timeout, interruption,
or loss of its parent. CI callers capture the expected parent before Python
starts; orphaned startup or a changed parent is rejected before launching work.
It sends TERM, escalates to KILL, and waits for children.
Linux uses a child subreaper for orphaned descendants. macOS uses a unique
inherited process cookie to find descendants that changed groups or sessions;
environment snapshots remain in memory. Nested supervisors retain ancestor
ownership so outer cleanup can recover their descendants too. Cleanup never
selects processes by executable name or all processes belonging to a user.

`runregression` uses the supplied `GKYL_PROCESS_GUARD` for each compile/test and
its worker coordinator. Surrounding CI supervision also covers older baseline
executables. Cleanup failure returns a nonzero status rather than reporting a
successful command. Supervisor infrastructure/cleanup errors stop the runner
before regression storage and cannot be acknowledged as simulation failures;
actual command execution failures also remain failures. Signals
received during cleanup still produce an interrupted status. Standalone timeout
escalation remains a timeout, while an unrelated SIGKILL remains a crash.
No containers or additional Jenkins permissions are needed.
As with any userspace supervisor, forcibly killing all supervisors, losing the
host, or an uninterruptible kernel task can prevent cleanup; Slurm allocation
recovery still runs when the Pipeline can finalize.

Verify local cleanup with:

```sh
python3 -m unittest discover -s ci/jenkins -p test_process_guard.py
```

On macOS these tests require permission to inspect the current user's process
environments. The opt-in disposable-controller tests
also exercise a real sandboxed Pipeline completing and being aborted.
