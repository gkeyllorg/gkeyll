# Local, trusted operator configuration. Keep outside repository checkouts.
# macOS: Homebrew service normally runs as your login user.
# Linux: use the installed service account and its configured Jenkins home.
JENKINS_HOME="$HOME/.jenkins"
JAVA_HOME="/absolute/path/to/java21"
JENKINS_PORT=8080
GKEYLL_CI_ROOT="$HOME/.local/share/gkeyll-ci"
PERSONAL_NODE_LABEL=personal
# Linux: select machines/mkdeps.linux.sh and machines/configure.linux.cpu.sh.
PERSONAL_MKDEPS_SCRIPT=machines/mkdeps.macos.sh
PERSONAL_CONFIGURE_SCRIPT=machines/configure.macos.sh
GKEYLL_CI_RUNNER_ID=your-unique-runner-name
# Optional: enable GitHub Checks later by setting both App ID and key path,
# then rerun setup while idle. Leave these commented for local reports.
# GKEYLL_CI_SETUP_GITHUB_APP_ID=123456
# GKEYLL_CI_SETUP_GITHUB_APP_OWNER=gkeyllorg
# GKEYLL_CI_SETUP_GITHUB_APP_PRIVATE_KEY_FILE="$HOME/.config/gkeyll/jenkins/github-app.pem"
# Existing protected files are required for noninteractive setup.
GKEYLL_CI_SETUP_ADMIN_USER=ci-admin
GKEYLL_CI_SETUP_EXECUTORS=1
GKEYLL_CI_SETUP_TOOLCHAIN_PATH="$PATH"
# Linux: systemd / jenkins. macOS: brew / jenkins-lts.
GKEYLL_CI_SETUP_SERVICE_MANAGER=brew
GKEYLL_CI_SETUP_SERVICE_NAME=jenkins-lts
