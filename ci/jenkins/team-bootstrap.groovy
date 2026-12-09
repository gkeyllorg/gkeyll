def nodeLabel = env.TEAM_WORKSTATION_NODE_LABEL?.trim()
if (!nodeLabel) error('TEAM_WORKSTATION_NODE_LABEL is not configured.')

def trustedRef = (env.GKEYLL_CI_TRUSTED_REF ?: 'main').trim()
def isSha = trustedRef ==~ /[0-9a-fA-F]{40}/
if (!isSha && (!(trustedRef ==~ /[A-Za-z0-9][A-Za-z0-9._\/-]*/)
    || trustedRef.contains('..') || trustedRef.contains('//')
    || trustedRef.endsWith('/') || trustedRef.endsWith('.') || trustedRef.endsWith('.lock'))) {
    error("GKEYLL_CI_TRUSTED_REF must be a safe branch or full SHA, got '${trustedRef}'.")
}

def trustedDir = '_trusted_ci'
def trustedRefspec = isSha
    ? "+${trustedRef}:refs/remotes/origin/trusted"
    : "+refs/heads/${trustedRef}:refs/remotes/origin/trusted"
node(nodeLabel) {
    def trustedCommit = ''
    dir(trustedDir) {
        deleteDir()
        checkout([
            $class: 'GitSCM',
            branches: [[name: 'refs/remotes/origin/trusted']],
            doGenerateSubmoduleConfigurations: false,
            extensions: [
                [$class: 'CleanBeforeCheckout'],
                [$class: 'CloneOption', depth: 1, honorRefspec: true, noTags: true, shallow: true]
            ],
            userRemoteConfigs: [[
                refspec: trustedRefspec,
                url: 'https://github.com/gkeyllorg/gkeyll.git'
            ]]
        ])
        trustedCommit = sh(returnStdout: true, script: 'git rev-parse HEAD').trim()
    }
    withEnv([
        'CI_TEAM_WORKSTATION_BOOTSTRAPPED=true',
        "CI_TRUSTED_CI_COMMIT=${trustedCommit}",
        "TRUSTED_CI_DIR=${env.WORKSPACE}/${trustedDir}"
    ]) {
        dir(env.WORKSPACE) {
            def workflow = env.CI_TEAM_ACK_SCAN == 'true' ? 'jenkinsfile.team_scan' : 'jenkinsfile.team_workstation'
            load "${env.WORKSPACE}/${trustedDir}/ci/jenkins/${workflow}"
        }
    }
}
