# Run setup on the controller login host. Use a fresh shared root.
GKEYLL_CI_CLUSTER=stellar_cpu
GKEYLL_CI_ROOT="/absolute/shared/path/$USER/gkeyll-ci"
JENKINS_HOME="$GKEYLL_CI_ROOT/jenkins_home"
JAVA_HOME=/absolute/path/to/java21
# Site/account policy: inspect your selected profile for required settings.
SLURM_CI_QOS=your-qos
# SLURM_CI_ACCOUNT=your-project
GKEYLL_CI_SETUP_GITHUB_USER=your-github-username
GKEYLL_CI_SETUP_GITHUB_TOKEN_FILE="$HOME/.config/gkeyll/jenkins/github.pat"
GKEYLL_CI_SETUP_ADMIN_USER=ci-admin
GKEYLL_CI_SETUP_EXECUTORS=1
