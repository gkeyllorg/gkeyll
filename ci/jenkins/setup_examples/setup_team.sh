# Run as the controller OS account. Agent account must be separate.
JENKINS_HOME=/var/lib/jenkins-gkeyll
JAVA_HOME=/absolute/path/to/java21
JENKINS_PORT=8082
GKEYLL_CI_ROOT=/absolute/agent/path/gkeyll-ci
TEAM_WORKSTATION_NODE_LABEL=gkeyll-agent
TEAM_WORKSTATION_MKDEPS_SCRIPT=machines/mkdeps.linux.sh
TEAM_WORKSTATION_CONFIGURE_SCRIPT=machines/configure.linux.cpu.sh
GKEYLL_CI_RUNNER_ID=your-unique-runner-name
# Optional: enable GitHub Checks later by setting both App ID and key path,
# then rerun setup while idle. Leave these commented for local reports.
# GKEYLL_CI_SETUP_GITHUB_APP_ID=123456
# GKEYLL_CI_SETUP_GITHUB_APP_OWNER=gkeyllorg
# GKEYLL_CI_SETUP_GITHUB_APP_PRIVATE_KEY_FILE="$HOME/.config/gkeyll/jenkins/github-app.pem"
# Same workstation, separate OS account: loopback reaches the controller.
GKEYLL_CI_SETUP_AGENT_HOST=127.0.0.1
CI_JENKINS_LOCAL_URL=http://127.0.0.1:8082
GKEYLL_CI_SETUP_AGENT_PORT=22
GKEYLL_CI_SETUP_AGENT_USER=gkeyll-agent
GKEYLL_CI_SETUP_AGENT_KEY_FILE=/protected/controller/path/agent-key
# Public host key, algorithm and base64 key; verify fingerprint independently.
GKEYLL_CI_SETUP_AGENT_HOST_KEY_FILE=/protected/controller/path/agent-host-key.pub
GKEYLL_CI_SETUP_AGENT_JAVA=/absolute/agent/path/java21/bin/java
GKEYLL_CI_SETUP_WORK_DIR=/absolute/agent/path/workspace
CI_JENKINS_READ_AUTH_FILE=/absolute/agent/path/jenkins-read.auth
# Minutes must divide 60, or be whole hours dividing 24; see README.team_workstation.md.
GKEYLL_CI_SETUP_SCAN_MINUTES=15
GKEYLL_CI_SETUP_EXECUTORS=1
GKEYLL_CI_SETUP_SERVICE_MANAGER=systemd
GKEYLL_CI_SETUP_SERVICE_NAME=jenkins
