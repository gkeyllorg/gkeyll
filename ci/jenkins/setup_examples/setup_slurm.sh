# Run setup on the controller login host. Use a fresh shared root.
GKEYLL_CI_CLUSTER=stellar_cpu
GKEYLL_CI_ROOT="/absolute/shared/path/$USER/gkeyll-ci"
JENKINS_HOME="$GKEYLL_CI_ROOT/jenkins_home"
JAVA_HOME=/absolute/path/to/java21
# Site/account policy: inspect your selected profile for required settings.
SLURM_CI_QOS=your-qos
# SLURM_CI_ACCOUNT=your-project
GKEYLL_CI_RUNNER_ID=your-unique-runner-name
# Optional: enable GitHub Checks later by setting both App ID and key path,
# then rerun setup while idle. Leave these commented for local reports.
# GKEYLL_CI_SETUP_GITHUB_APP_ID=123456
# GKEYLL_CI_SETUP_GITHUB_APP_OWNER=gkeyllorg
# GKEYLL_CI_SETUP_GITHUB_APP_PRIVATE_KEY_FILE="$HOME/.config/gkeyll/jenkins/github-app.pem"
GKEYLL_CI_SETUP_ADMIN_USER=ci-admin
GKEYLL_CI_SETUP_EXECUTORS=1
