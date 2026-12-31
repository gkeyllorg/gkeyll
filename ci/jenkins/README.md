# Gkeyll Jenkins CI

Use CI to build and test a **candidate** PR, branch, or commit against a
**baseline** revision. For a PR, CI uses its target branch as the baseline.
For another comparison, supply both references.

## Start here

Choose a platform, then follow the [setup guide](README.setup.md). Setup and
normal operation use the CLI; the Jenkins browser is optional. You can start
without a GitHub App and [enable GitHub reporting later](README.setup.md#enable-github-reporting-later).
Local reporting still needs network access to fetch code and repository information.

| Platform | When to use it | Run and inspect builds |
| --- | --- | --- |
| Personal | Test selected revisions on your computer. | [Personal guide](README.personal.md) |
| Slurm | Submit CPU or GPU tests to a cluster. | [Slurm guide](README.slurm_cluster.md) |
| Team | Automatically test PRs targeting `main` on a shared workstation. | [Team guide](README.team_workstation.md) |

The **controller** is the Jenkins service that manages jobs; the **agent** runs
build commands. Personal and Slurm installations use the controller host as the
agent, with Slurm tests running on compute nodes. Team installations use a
separate SSH agent account.

## Run and follow a build

Run commands from the root of your Gkeyll checkout, using the account that ran
setup. The CLI reuses the saved connection settings. These examples use personal
CI; replace `personal` with `slurm` or `team` as appropriate:

```sh
./ci/jenkins/gkeyll-ci.sh personal run --pr 1234 --follow
# Or select both revisions:
./ci/jenkins/gkeyll-ci.sh personal run \
  --candidate-ref feature/new-solver --baseline-ref main --follow
```

Replace example PR numbers and refs with your own. References accept branch
names or full 40-character commit SHAs. Do not combine `--pr` with explicit refs.
For automatic team PR builds, [select the correct child job](README.team_workstation.md#automatic-pr-jobs).

`run` first prints a **queue ID**. Once Jenkins starts the job, `--follow` prints
its **build number** and streams the console. These are different identifiers;
use the build number for reports and artifacts. Ctrl-C stops following without
cancelling the build. Omit `--follow` to submit and return immediately.

```sh
./ci/jenkins/gkeyll-ci.sh personal recent --limit 5
./ci/jenkins/gkeyll-ci.sh personal follow --build 42
./ci/jenkins/gkeyll-ci.sh personal abort --build 42
# For work that has not started:
./ci/jenkins/gkeyll-ci.sh personal abort --queue 7
```

In Jenkins, open the job's **Build with Parameters** page and set `CANDIDATE_PR`,
or both `CANDIDATE_REF` and `BASELINE_REF`. Use
`./ci/jenkins/gkeyll-ci.sh PLATFORM COMMAND --help` for CLI options.

## Inspect a result

1. Find the build number with `active` or `recent`, then inspect it:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh personal info --build 42
   ```

2. Fetch the report first, or download all artifacts for diagnosis:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh personal artifact --build 42 --fetch --only ci-report.md
   # Use a different destination for a second download:
   ./ci/jenkins/gkeyll-ci.sh personal artifact --build 42 --fetch --output-dir build-42-details
   ```

   The first command creates `gkeyll-ci-build-42/ci-report.md`. Open that file
   and start with the failed stage or test. Downloads require a new destination;
   `--only PATH[,PATH...]` selects files. Without `--fetch`, `artifact` lists them.
3. If more detail is needed, use the downloaded files below. In the browser,
   open the build's **Console Output** or **Artifacts** instead.

| To investigate | Open |
| --- | --- |
| A failed stage | `ci-report.md`, then the console and named build/test logs |
| A warning or timing comparison | `ci-report-details.md`, then `ci-observation-logs/` |
| Which revisions and settings were used | `ci-selection.txt`; on Slurm, `ci-slurm-profile.json` |
| Which differences were acknowledged | The Acknowledgments section of `ci-report.md` |
| Which acknowledgment list and source were used | `ci-ok2fail-input.txt`, `ci-ok2fail-effective.txt`, and `ci-ok2fail.json` |
| Saved measurements | `ci-candidate-observations.json` and `ci-baseline-observations.json` |

Some artifacts are absent when a build stops before the corresponding stage.
Download anything you need before Jenkins's build-retention policy removes it.

With App reporting enabled, open the commit or PR's **Checks** and select
`Gkeyll / personal / RUNNER`, `Gkeyll / slurm / RUNNER`, or
`Gkeyll / team / RUNNER`. Use the matching runner and build when several machines
or reruns are listed. If publication fails, inspect the local Jenkins artifacts.
CI reports use Checks rather than PR comments.

Warnings and timing comparisons are advisory; they do not change pass/fail.
For an unexpected timing alert, check the measurement dates, workers, and hardware
in `ci-report-details.md` before drawing a conclusion. Baseline measurements are
reused from the cache. **Comparison unavailable** means evidence is missing or
incompatible, including older caches without observations; it does not mean a
clean comparison. Do not rebuild a valid cache solely to obtain these reports.

## Candidate freshness

If CI says the candidate is behind its baseline, merge or rebase the baseline
into the candidate and rerun. For an intentional historical comparison, add
`--allow-behind-candidate`, or select `ALLOW_BEHIND_CANDIDATE` in Jenkins.

## Dependency and OpenADAS caches

CI stores compiled dependencies under `$GKEYLL_CI_ROOT/dependency-cache/<platform>/`
and ADAS source and table files under `$GKEYLL_CI_ROOT/adas-cache/`. Cache entries
are published only after validation. Reuse checks directory entries, symlink targets,
file contents, and execute permissions against the cache manifest. If CI cannot
read or search a cached directory, it reports a cache miss. Slurm test jobs
load the matching build's runtime paths.
Each build gets private dependency paths;
the baseline cache also records the dependency key. Candidate changes to a build
script cause a private build until that revision becomes the reviewed baseline.
Candidate and baseline check the dependency key independently. On a miss, each
builds under its own `gkylsoft`. A completed baseline build can publish a
relocated snapshot, replacing a damaged entry. If two dependency names collide
on the cache filesystem, publication fails and the baseline keeps its local
installation. The snapshot preserves the paths of discovered launcher helpers
so they can find adjacent data files. For ELF files, CI uses
`file` to identify executables. It also uses `objdump -p` when an older
position-independent executable resembles a shared library with an entry point. On macOS,
publication follows the library references of each copied executable and library.
This includes inherited runpaths and optional libraries present on the build
machine. If relocation
changes which library a reference loads, publication fails and reports the
affected image and library. Reuse checks that recorded host library paths
still exist and supply the CPU architectures used during publication. The
snapshot format is part of the cache key, so the first build with a new format
rebuilds dependencies on each platform.
These integrity checks detect changed files; they do not provide isolation from
code deliberately run under the same OS account as the shared cache.

The compiled dependency key covers `install-deps/mkdeps.sh`, the tracked
`install-deps/build-*.sh` scripts, `configure`, `Makefile`, the selected machine `mkdeps`
and configure scripts, and the selected Slurm module and profile scripts. The
Slurm driver and profile are hashed from the trusted CI snapshot; historical
candidate or baseline checkouts need not contain them. The
ADAS key covers `install-deps/mkdeps.sh`, `install-deps/download-adas.sh`,
`gyrokinetic/data/adas/download_adas.py`, and
`gyrokinetic/data/adas/process_adas.py`. Toolchain settings and
`GKEYLL_CI_DEPENDENCY_EPOCH` also enter the compiled dependency key. Increment
that optional epoch when an external toolchain or unpinned upstream dependency
changes without a tracked script change. An empty epoch is valid.
If a candidate adds a dependency, its changed build inputs cause a local build.
The baseline can publish the new installation after the change is reviewed.
Installed libraries under its private `gkylsoft` are carried into the cache;
an unfamiliar include or library path in `config.mak` prevents publication until
the snapshot helper supports that path. The local build can still complete.

On an ADAS cache hit, CI makes no OpenADAS request. A maintainer may set
`GKEYLL_CI_ADAS_REFRESH=true` to fetch fresh data; if OpenADAS returns HTTP 5xx
or is unreachable, CI uses the complete matching cached set and reports the
outage. Without a matching set, CI fails at the dependency stage. Cache status
and any outage appear in the Check and archived `ci-*-adas-cache.txt` and
`ci-*-dependency-cache.txt` files.
OpenADAS requests have a 30-second socket timeout; a complete download attempt
has a 10-minute deadline so a stalled server cannot hold the cache lock forever.

## Regression differences

An acknowledgment list names tests whose output is expected to change. Each
entry permits numerical differences and changes in output layout: grid dimensions,
cell counts, domain bounds, array component counts, and dynvector component or
sample counts within the same file type. Compatible files still undergo numerical
comparison. When layouts differ, CI validates the files but cannot establish
numerical agreement between them.

Acknowledgments apply only to valid output. Candidate and baseline files must be
readable and complete, with finite data and timestamps and valid grid geometry. Crashes,
timeouts, compilation or unit-test failures, missing expected files, NaNs,
infinities, and changes in file type, topology, or structural multiblock metadata
still fail CI. New tests and additional diagnostic files need no acknowledgment
when they have no baseline counterpart. Tests must still run successfully, and
all output must pass validation.

Supply a file for one build or share a list through GitHub using the workflows
below. An uploaded file replaces the GitHub-derived list for that build; an
empty upload acknowledges nothing. Without an upload, CI looks for matching
GitHub comments. Each build keeps the list selected when it starts.

### Supply a list for one build

1. Create a UTF-8 file with one test per line and an optional reason:

   ```text
   moments/rt_euler_sodshock # Expected difference from the revised numerical method
   ```

   Copy names from the report. Qualified names such as
   `moments/creg/rt_euler_sodshock` and `moments/rt_euler_sodshock` work, as do
   unambiguous basenames. Wildcards are not supported. Put an optional reason
   after `#` on the same line; standalone comments and blank lines are ignored.
   A missing reason appears as "Unspecified" in the report and does not affect
   acknowledgment. The file limit is 32 KiB.
2. Submit it with the build:

   ```sh
   ./ci/jenkins/gkeyll-ci.sh personal run --pr 1234 --ok2fail accepted-tests.txt --follow
   ```

   Use the same flag for Slurm or team CI. Relative paths resolve from your
   current directory. Bare `--ok2fail` reads the local, Git-ignored
   `ci/jenkins/expected_regression_diffs.txt`; merely keeping that file on disk
   does not activate it. A missing or invalid selected file is an error.

   Alternatively, upload the file through **GKEYLL_CI_OK2FAIL_FILE** in Jenkins
   **Build with Parameters**. Select a file on the computer running your browser,
   not a path on the Jenkins agent. Both methods freeze the uploaded contents.
3. After the build, check `ci-ok2fail-effective.txt` for the loaded entries and
   the Acknowledgments section of `ci-report.md` for their outcomes. The report
   distinguishes numerical differences from output layout changes, includes
   file-level details, and identifies entries that matched no executed test.

### Share a list through GitHub

Prepare a file in the same format as above. Install GitHub CLI and authenticate
as yourself with `gh auth login`, then publish the list:

```sh
./ci/jenkins/gkeyll-ci.sh ok2fail --pr 1234 --ok2fail accepted-tests.txt
# Or use the local default file:
./ci/jenkins/gkeyll-ci.sh ok2fail --pr 1234 --ok2fail
```

This needs neither Jenkins access nor an App key. The command fills in both
revision SHAs, updates your dedicated acknowledgment comment, and prints its URL.
After either revision changes, rerun it for the new comparison. Publish an empty
list to clear your acknowledgments; deleting a comment can expose an older list.

Personal and Slurm users must submit another build after updating a comment.
Team CI polls for changes and queues a fresh PR build when the effective list
changes. A controller operator can request polling immediately with
`./ci/jenkins/gkeyll-ci.sh team scan`.

For a comparison outside a PR, repository writers can publish a commit comment:

```sh
./ci/jenkins/gkeyll-ci.sh ok2fail --commit COMMIT --baseline-ref main --ok2fail accepted-tests.txt
```

To post manually, put this block in a **GitHub PR or commit comment**, replacing
both SHAs with the exact full revisions being compared:

````markdown
### Gkeyll CI acknowledgments

```gkeyll-ok2fail
version=1
candidate=0123456789abcdef0123456789abcdef01234567
baseline=abcdef0123456789abcdef0123456789abcdef01

moments/rt_euler_sodshock # Expected difference from the revised numerical method
```
````

Only the PR author or a repository writer can authorize a PR list; commit-page
lists require repository write access. The newest matching authorized PR list
wins, with commit comments as a fallback. Lists are not combined. If lookup or
permission verification fails, CI warns and uses no unverifiable entries.
Without an App, use PR-author comments or an explicit file: anonymous access
cannot verify other authors' repository write permissions.

## Retained data and cleanup

Fetch artifacts before starting another run if you need to keep a candidate's
files. The latest candidate tree remains until the next run, while a valid
baseline is reused. CI stores these under:

```text
$GKEYLL_CI_ROOT/candidate-cache/<platform>/<build-tag>/<candidate-sha>/
$GKEYLL_CI_ROOT/baseline-cache/<platform>/<baseline-sha>/
```

Each tree contains the `gkeyll/` checkout and `gkylsoft/` installation/results.
Do not manually delete trees used by running builds or Slurm jobs. If cleanup
fails, restore Jenkins/scheduler access and inspect the reported error before
retrying. For a cluster, follow the [Slurm recovery steps](README.slurm_cluster.md#retained-data-and-cleanup).

To change controller settings, credentials, or machine configuration, edit the
protected setup file and follow [update a managed installation](README.setup.md#update-a-managed-installation).
Shell overrides affect the current CLI invocation; they do not update Jenkins's
persistent configuration.
