// Called with validated data by startup/admin execution. Never log input data.
import jenkins.model.Jenkins
import groovy.json.JsonOutput
import groovy.json.JsonSlurper

def j = Jenkins.get()
j.checkPermission(Jenkins.ADMINISTER)
if (System.getProperty('java.specification.version') != '21') throw new IllegalStateException('Controller requires Java 21')
if (Jenkins.VERSION != '2.580.3') throw new IllegalStateException('Unsupported Jenkins version')
def root = new File(j.rootDir, 'gkeyll-ci')
def state = new JsonSlurper().parse(new File(root, 'state.json'))
if (state.id != data.id) throw new IllegalStateException('Controller identity mismatch')
def v = data.values
def githubReporting = !!v.GKEYLL_CI_SETUP_GITHUB_APP_ID
if (v.GKEYLL_CI_SETUP_ADMIN_USER.toLowerCase(java.util.Locale.ROOT) in ['gkeyll-cache-reader', 'authenticated', 'anonymous', 'system', 'unknown']) throw new IllegalStateException('Reserved administrator identity')
def result = [id: state.id, ready: false, reporting: githubReporting ? 'github' : 'local', differences: []]
def appKeyText = {
    def text = new File(v.GKEYLL_CI_SETUP_GITHUB_APP_PRIVATE_KEY_FILE).text.trim()
    if (text.startsWith('-----BEGIN RSA PRIVATE KEY-----')) {
        def parser = j.pluginManager.uberClassLoader.loadClass('org.bouncycastle.openssl.PEMParser').newInstance(new StringReader(text))
        try {
            def bytes = parser.readObject().privateKeyInfo.encoded
            text = '-----BEGIN PRIVATE KEY-----\n' + Base64.getMimeEncoder(64, '\n'.bytes).encodeToString(bytes) + '\n-----END PRIVATE KEY-----'
        } finally { parser.close() }
    }
    return text
}
def verifyApp = { credential ->
    // Resolve tokens through the native plugin; never print response bodies or tokens.
    def token = credential.password.plainText
    def get = { path ->
        def connection = new URL('https://api.github.com/' + path).openConnection()
        connection.connectTimeout = 15000
        connection.readTimeout = 15000
        connection.setRequestProperty('Authorization', 'Bearer ' + token)
        connection.setRequestProperty('Accept', 'application/vnd.github+json')
        try {
            if (connection.responseCode != 200) throw new IllegalStateException('GitHub App access verification failed')
            return connection.inputStream.withCloseable { new JsonSlurper().parse(it) }
        } finally { connection.disconnect() }
    }
    // Repository selection is explicit; no search across arbitrary installations.
    def repositories = get('installation/repositories?per_page=100').repositories
    if (!repositories.any { it.full_name == 'gkeyllorg/gkeyll' }) throw new IllegalStateException('GitHub App lacks gkeyll repository access')
    get('repos/gkeyllorg/gkeyll/commits/main/check-runs')
    get('repos/gkeyllorg/gkeyll/pulls?per_page=1')
}
def digest = { file ->
    def bytes = file.bytes
    if (file.absolutePath == new File(j.rootDir, 'jobs/' + v.JENKINS_JOB + '/config.xml').absolutePath) {
        // Pipeline properties() records runtime actions and can reorder properties.
        // Neither changes the installed configuration represented by this check.
        def xml = new XmlParser(false, false).parse(file)
        xml.actions.toList().each { xml.remove(it) }
        xml.properties.each { properties ->
            properties.children().sort { a, b -> a.name().toString() <=> b.name().toString() }
        }
        bytes = groovy.xml.XmlUtil.serialize(xml).getBytes('UTF-8')
    }
    java.security.MessageDigest.getInstance('SHA-256').digest(bytes).encodeHex().toString()
}
def emit = { println 'GKEYLL_RESULT=' + JsonOutput.toJson(result) }
def frozenSite = { install ->
    def site = j.updateCenter.sites[0]
    if (!site.data) throw new IllegalStateException('Update center unavailable')
    data.artifacts.each { name, metadata ->
        def plugin = new hudson.model.UpdateSite.Plugin(site, name, net.sf.json.JSONObject.fromObject(metadata))
        if (plugin.version != metadata.version) throw new IllegalStateException('Invalid plugin lock')
        if (install) site.data.plugins[name] = plugin
    }
    site
}
if (data.operation == 'validate-lock') {
    frozenSite(false)
    result.ready = true
    emit()
    return
}
// Inspect remains read-only: no user creation, agent launch, or job saves.
if (data.operation == 'inspect') {
    if (new File(root, 'setup-in-progress').exists()) result.differences << 'setup update incomplete'
    if (jenkins.model.JenkinsLocationConfiguration.get().url != v.JENKINS_URL.replaceAll('/+$', '') + '/') result.differences << 'controller URL differs'
    def applied = new File(root, 'applied.json')
    if (!applied.exists() || new JsonSlurper().parse(applied).values != v) result.differences << 'settings not applied'
    def job = j.getItemByFullName(v.JENKINS_JOB)
    if (!job) result.differences << 'job missing'
    if (data.mode == 'team' && !j.getComputer(v.GKEYLL_CI_SETUP_NODE_NAME)?.online) result.differences << 'agent offline'
    if (job && job.disabled) result.differences << 'job disabled'
    if (data.mode == 'team') {
        def scanner = j.getItemByFullName(v.JENKINS_JOB + '-acknowledgments')
        if (!scanner || scanner.disabled) result.differences << 'acknowledgment scanner missing or disabled'
    }
    def manifest = new File(root, 'manifest.json')
    if (!manifest.exists()) result.differences << 'verification manifest missing'
    else new JsonSlurper().parse(manifest).each { path, hash ->
        def file = new File(path)
        if (!file.exists() || digest(file) != hash) result.differences << 'managed configuration changed: ' + file.name
    }
    data.plugins.each { name, version ->
        def plugin = j.pluginManager.getPlugin(name)
        if (!plugin?.active || plugin.version != version) result.differences << 'plugin unavailable: ' + name
    }
    def node = data.mode == 'team' ? j.getNode(v.GKEYLL_CI_SETUP_NODE_NAME) : j
    if (node?.channel) {
        def cache = new hudson.FilePath(node.channel, v.CI_JENKINS_READ_AUTH_FILE)
        if (!cache.exists() || cache.readToString().trim() != new File(root, 'cache.auth').text.trim()) result.differences << 'cache credential file missing or changed'
    }
    def reader = hudson.model.User.getById('gkeyll-cache-reader', false)
    def expectedAuth = new File(root, 'cache.auth')
    def token = expectedAuth.exists() ? expectedAuth.text.trim().split(':', 2) : []
    def property = reader?.getProperty(jenkins.security.ApiTokenProperty)
    if (token.size() != 2 || !token[0].equalsIgnoreCase('gkeyll-cache-reader') || property?.tokenStore?.findMatchingToken(token[1]) == null) {
        result.differences << 'cache-reader token missing or revoked'
    }
    if (reader && job) {
        def context = hudson.security.ACL.as2(reader.impersonate2())
        try {
            if (!j.hasPermission(Jenkins.READ) || !job.hasPermission(hudson.model.Item.READ) || j.hasPermission(Jenkins.ADMINISTER) || job.hasPermission(hudson.model.Item.BUILD)) result.differences << 'cache-reader permissions differ'
        } finally { context.close() }
    }
    if (data.mode != 'team' && j.toComputer().offline) result.differences << 'local node offline'
    if (githubReporting) {
        if (j.pluginManager.getPlugin('credentials')?.active && j.pluginManager.getPlugin('github-branch-source')?.active) {
            def loader = j.pluginManager.uberClassLoader
            def provider = loader.loadClass('com.cloudbees.plugins.credentials.SystemCredentialsProvider').getInstance()
            def prefix = data.mode == 'personal' ? 'PERSONAL_' : data.mode == 'team' ? 'TEAM_WORKSTATION_' : 'SLURM_CI_'
            def credential = provider.credentials.find { it.id == v[prefix + 'GITHUB_CREDENTIAL_ID'] }
            def type = loader.loadClass('org.jenkinsci.plugins.github_branch_source.GitHubAppCredentials')
            if (!credential || !type.isInstance(credential)) result.differences << 'GitHub App credential missing or wrong type'
            else if (credential.appID != v.GKEYLL_CI_SETUP_GITHUB_APP_ID || credential.privateKey.plainText != appKeyText() || credential.repositoryAccessStrategy.class.name != 'org.jenkinsci.plugins.github_branch_source.app_credentials.AccessSpecifiedRepositories' || credential.repositoryAccessStrategy.owner != v.GKEYLL_CI_SETUP_GITHUB_APP_OWNER || credential.repositoryAccessStrategy.repositories != ['gkeyll'] || credential.defaultPermissionsStrategy.name() != 'INHERIT_ALL') result.differences << 'GitHub App credential differs from input'
            else { try { verifyApp(credential) } catch (Exception ignored) { result.differences << 'GitHub App access verification failed' } }

        } else { result.differences << 'GitHub App credential plugins unavailable; rerun setup to install or activate them' }
    }
    result.ready = result.differences.empty
    emit()
    return
}
// The client can disconnect while this script keeps running. Keep exclusion on
// the controller, with a separate file from the client's flock. Never unlink it:
// every invocation must lock the same inode, including after a client timeout.
def applyChannel = java.nio.channels.FileChannel.open(new File(root, 'apply.lock').toPath(), java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.WRITE)
def applyLock = null
try {
try { applyLock = applyChannel.tryLock() } catch (java.nio.channels.OverlappingFileLockException ignored) { }
if (applyLock == null) {
    result.busy = true
    result.differences << 'another configurator is running; wait and rerun setup'
    emit()
    return
}
def priorQuiet = j.quietingDown
def phase = 'preflight'
def completed = []
def enter = { name ->
    if (phase != 'preflight') completed << phase
    phase = name
    new File(root, 'progress.json').text = JsonOutput.toJson([phase: phase, completed: completed])
}
def busy = {
    j.queue.items.length || j.getAllItems(hudson.model.Job).any { job -> job.builds.any { it.building } } || j.computers.any { c -> c.executors.any { it.busy } } || j.getAllItems().any { it.hasProperty('computation') && it.computation?.building }
}
try {
if (busy()) {
    result.busy = true
    result.differences << 'controller busy'
    emit()
    return
}
if (!priorQuiet) new File(root, 'maintenance-owned').text = 'setup\n'
j.doQuietDown()
if (busy()) {
    if (!priorQuiet) {
        j.doCancelQuietDown()
        new File(root, 'maintenance-owned').delete()
    }
    result.busy = true
    emit()
    return
}
new File(root, 'setup-in-progress').text = 'updating\n'
enter('backup')
def backup = new File(root, 'backups/' + System.currentTimeMillis())
backup.mkdirs()
java.nio.file.Files.setPosixFilePermissions(backup.toPath(), java.nio.file.attribute.PosixFilePermissions.fromString('rwx------'))
['config.xml', 'credentials.xml', 'io.jenkins.plugins.thememanager.ThemeManagerPageDecorator.xml', 'jenkins.model.JenkinsLocationConfiguration.xml', 'gkeyll-ci/bootstrap.json', 'init.groovy.d/01-gkeyll.groovy'].each { name ->
    def file = new File(j.rootDir, name)
    if (file.exists()) {
        def target = new File(backup, name)
        target.parentFile.mkdirs()
        java.nio.file.Files.copy(file.toPath(), target.toPath())
    }
}
['secrets/master.key', 'secrets/hudson.util.Secret'].each { name ->
    def file = new File(j.rootDir, name)
    if (file.exists()) {
        def target = new File(backup, name)
        target.parentFile.mkdirs()
        java.nio.file.Files.copy(file.toPath(), target.toPath())
    }
}
def oldNode = j.getNode(v.GKEYLL_CI_SETUP_NODE_NAME)
if (oldNode) new File(backup, 'node.xml').text = Jenkins.XSTREAM2.toXML(oldNode)
def oldJob = j.getItemByFullName(v.JENKINS_JOB)
if (oldJob) {
    def expected = data.mode == 'team' ? 'org.jenkinsci.plugins.workflow.multibranch.WorkflowMultiBranchProject' : 'org.jenkinsci.plugins.workflow.job.WorkflowJob'
    if (oldJob.class.name != expected) throw new IllegalStateException('Managed job type mismatch')
    new File(backup, 'job.xml').text = oldJob.configFile.asString()
    oldJob.disabled = true
    oldJob.save()
}
if (data.mode == 'team') {
    def scanner = j.getItemByFullName(v.JENKINS_JOB + '-acknowledgments')
    if (scanner) {
        if (scanner.class.name != 'org.jenkinsci.plugins.workflow.job.WorkflowJob') throw new IllegalStateException('Scanner job type mismatch')
        new File(backup, 'acknowledgment-job.xml').text = scanner.configFile.asString()
        scanner.disabled = true
        scanner.save()
    }
}
// Quiet mode does not stop folder indexing. Disabling the managed folder blocks
// new scans; catch a scan that started before the disable before changing it.
if (busy()) {
    result.busy = true
    result.differences << 'controller busy; setup remains in maintenance until rerun'
    emit()
    return
}
// Refresh only after administrative authentication, busy checks and backup.
// Atomic replacement also prevents truncating an accidentally linked old file.
def privateReplace = { file, text ->
    file.parentFile.mkdirs()
    def temporary = java.nio.file.Files.createTempFile(file.parentFile.toPath(), '.gkeyll-', '.tmp')
    try {
        java.nio.file.Files.setPosixFilePermissions(temporary, java.nio.file.attribute.PosixFilePermissions.fromString('rw-------'))
        java.nio.file.Files.writeString(temporary, text)
        java.nio.file.Files.move(temporary, file.toPath(), java.nio.file.StandardCopyOption.REPLACE_EXISTING, java.nio.file.StandardCopyOption.ATOMIC_MOVE)
    } finally { java.nio.file.Files.deleteIfExists(temporary) }
}
privateReplace(new File(j.rootDir, 'init.groovy.d/01-gkeyll.groovy'), data.bootstrapScript)
privateReplace(new File(root, 'bootstrap.json'), JsonOutput.toJson([user:v.GKEYLL_CI_SETUP_ADMIN_USER, password:v.GKEYLL_CI_SETUP_ADMIN_PASSWORD_FILE, auth:v.JENKINS_CLI_AUTH_FILE]))
enter('plugins')
def plugins = data.plugins
if (!plugins) throw new IllegalStateException('Plugin lock is required')
def missing = plugins.findAll { name, version -> !j.pluginManager.getPlugin(name) }
def incompatible = plugins.findAll { name, version -> j.pluginManager.getPlugin(name) && j.pluginManager.getPlugin(name).version != version }
if (incompatible) {
    result.differences << 'installed plugin versions differ from lock'
    emit()
    return
}
if (plugins.any { name, version -> j.pluginManager.getPlugin(name) && !j.pluginManager.getPlugin(name).active }) {
    result.restart = true
    result.differences << 'Required plugins are inactive; enable/restart and rerun setup'
    emit()
    return
}
if (missing) {
    // URLs in the reviewed lock pin exact artifacts. Jenkins manages installation.
    // Use update-center jobs so dependencies are managed by Jenkins itself.
    j.updateCenter.sites.each { it.updateDirectlyNow(true) }
    // Frozen artifact hashes and dependencies prevent implicit version changes.
    frozenSite(true)
    missing.each { name, version ->
        def plugin = j.updateCenter.getPlugin(name, new hudson.util.VersionNumber(version))
        if (!plugin || plugin.version != version) throw new IllegalStateException('Locked plugin unavailable')
        def installed = plugin.deploy(false).get()
        if (installed.error) throw new IllegalStateException('Plugin installation failed')
    }
    result.restart = true
    emit()
    return
}
// All referenced plugin classes are resolved only after installation/restart.
def cl = j.pluginManager.uberClassLoader
def cls = { name -> cl.loadClass(name) }
enter('permissions and environment')
def matrix = cls('hudson.security.GlobalMatrixAuthorizationStrategy').newInstance()
def userEntry = { name -> cls('org.jenkinsci.plugins.matrixauth.PermissionEntry').user(name) }
matrix.add(Jenkins.ADMINISTER, userEntry(v.GKEYLL_CI_SETUP_ADMIN_USER))
def reader = 'gkeyll-cache-reader'
matrix.add(Jenkins.READ, userEntry(reader))
matrix.add(hudson.model.Item.READ, userEntry(reader))
j.authorizationStrategy = matrix
j.numExecutors = data.mode == 'team' ? 0 : v.GKEYLL_CI_SETUP_EXECUTORS.toInteger()
def prefix = data.mode == 'personal' ? 'PERSONAL_' : data.mode == 'team' ? 'TEAM_WORKSTATION_' : 'SLURM_CI_'
def environment = v.findAll { name, value -> !name.startsWith('GKEYLL_CI_SETUP_') && !(name in ['JENKINS_CLI_AUTH_FILE', 'JENKINS_HOME', 'JAVA_HOME', 'JENKINS_URL']) && value instanceof String }
if (data.mode == 'slurm') {
    def arraysFile = new File(v.GKEYLL_CI_SLURM_OVERRIDES_FILE)
    arraysFile.parentFile.mkdirs()
    java.nio.file.Files.setPosixFilePermissions(arraysFile.parentFile.toPath(), java.nio.file.attribute.PosixFilePermissions.fromString('rwx------'))
    if (arraysFile.exists()) java.nio.file.Files.copy(arraysFile.toPath(), new File(backup, 'slurm-arrays.json').toPath())
    arraysFile.text = JsonOutput.toJson([profile:v.GKEYLL_CI_CLUSTER, arrays:data.profile.findAll { key, value -> value instanceof List }])
    java.nio.file.Files.setPosixFilePermissions(arraysFile.toPath(), java.nio.file.attribute.PosixFilePermissions.fromString('rw-------'))
}
environment.GKEYLL_CI_INSTALLATION_ID = state.id
environment.PATH = v.GKEYLL_CI_SETUP_TOOLCHAIN_PATH
j.globalNodeProperties.replaceBy([new hudson.slaves.EnvironmentVariablesNodeProperty(environment.collect { key, value -> new hudson.slaves.EnvironmentVariablesNodeProperty.Entry(key, value) })])
if (data.mode != 'team') {
    j.labelString = v[prefix + 'NODE_LABEL'] ?: v.GKEYLL_CI_CLUSTER
    // The pinned Jenkins baseline exposes this field only through a getter.
    def workspaceField = Jenkins.getDeclaredField('workspaceDir')
    workspaceField.accessible = true
    workspaceField.set(j, v.GKEYLL_CI_SETUP_WORK_DIR + '/${ITEM_FULL_NAME}')
}
j.save()
def location = jenkins.model.JenkinsLocationConfiguration.get()
location.url = v.JENKINS_URL.replaceAll('/+$', '') + '/'
location.save()
// Reconcile native App credentials; token renewal belongs to the plugin.
enter('credentials')
def provider = cls('com.cloudbees.plugins.credentials.SystemCredentialsProvider').getInstance()
def credentials = provider.credentials
def scope = cls('com.cloudbees.plugins.credentials.CredentialsScope').GLOBAL
def credentialId = v[prefix + 'GITHUB_CREDENTIAL_ID']
if (githubReporting) {
    def appKey = appKeyText()
    def type = cls('org.jenkinsci.plugins.github_branch_source.GitHubAppCredentials')
    def credential = type.newInstance(scope, credentialId, 'Gkeyll Checks', v.GKEYLL_CI_SETUP_GITHUB_APP_ID, hudson.util.Secret.fromString(appKey))
    credential.defaultPermissionsStrategy = cls('org.jenkinsci.plugins.github_branch_source.app_credentials.DefaultPermissionsStrategy').INHERIT_ALL
    credential.repositoryAccessStrategy = cls('org.jenkinsci.plugins.github_branch_source.app_credentials.AccessSpecifiedRepositories').newInstance(v.GKEYLL_CI_SETUP_GITHUB_APP_OWNER, ['gkeyll'])
    def existing = credentials.find { it.id == credentialId }
    if (!existing || !type.isInstance(existing) || existing.appID != credential.appID || existing.privateKey.plainText != appKey || existing.repositoryAccessStrategy.class != credential.repositoryAccessStrategy.class || existing.repositoryAccessStrategy.owner != v.GKEYLL_CI_SETUP_GITHUB_APP_OWNER || existing.repositoryAccessStrategy.repositories != ['gkeyll'] || existing.defaultPermissionsStrategy != credential.defaultPermissionsStrategy) {
        if (existing) credentials.remove(existing)
        credentials.add(credential)
    }
}
provider.save()
// Import a stable cache-reader token and verify restricted permissions.
def readAuth = new File(root, 'cache.auth').text.trim()
def readToken = readAuth.split(':', 2)[1]
def readUser = hudson.model.User.getById(reader, false)
if (readUser == null) readUser = j.securityRealm.createAccount(reader, java.util.UUID.randomUUID().toString())
def tokenProperty = readUser.getProperty(jenkins.security.ApiTokenProperty)
if (tokenProperty.tokenStore.findMatchingToken(readToken) == null) {
    tokenProperty.tokenStore.addFixedNewToken('gkeyll-cache', readToken, null)
    readUser.save()
}
def theme = cls('io.jenkins.plugins.thememanager.ThemeManagerPageDecorator').get()
theme.theme = cls('io.jenkins.plugins.darktheme.DarkThemeManagerFactory').newInstance()
theme.disableUserThemes = false
theme.save()
enter('node')
def agent = j
if (data.mode == 'team') {
    if (v.GKEYLL_CI_SETUP_AGENT_USER == System.getProperty('user.name')) throw new IllegalStateException('Agent requires a separate OS account')
    def keyId = 'gkeyll-agent-ssh'
    def keySource = cls('com.cloudbees.jenkins.plugins.sshcredentials.impl.BasicSSHUserPrivateKey$DirectEntryPrivateKeySource').newInstance(new File(v.GKEYLL_CI_SETUP_AGENT_KEY_FILE).text)
    def phrase = v.GKEYLL_CI_SETUP_AGENT_PASSPHRASE_FILE ? new File(v.GKEYLL_CI_SETUP_AGENT_PASSPHRASE_FILE).text.trim() : ''
    def key = cls('com.cloudbees.jenkins.plugins.sshcredentials.impl.BasicSSHUserPrivateKey').newInstance(scope, keyId, v.GKEYLL_CI_SETUP_AGENT_USER, keySource, phrase, 'Gkeyll agent')
    def oldKey = credentials.find { it.id == keyId }
    def keyChanged = !oldKey || oldKey.username != key.username || oldKey.privateKeys != key.privateKeys || oldKey.passphrase?.plainText != key.passphrase?.plainText
    def launcher = cls('hudson.plugins.sshslaves.SSHLauncher').newInstance(v.GKEYLL_CI_SETUP_AGENT_HOST, v.GKEYLL_CI_SETUP_AGENT_PORT.toInteger(), keyId)
    launcher.javaPath = v.GKEYLL_CI_SETUP_AGENT_JAVA
    launcher.sshHostKeyVerificationStrategy = cls('hudson.plugins.sshslaves.verifiers.ManuallyProvidedKeyVerificationStrategy').newInstance(new File(v.GKEYLL_CI_SETUP_AGENT_HOST_KEY_FILE).text.trim())
    agent = j.getNode(v.GKEYLL_CI_SETUP_NODE_NAME)
    def pending = new File(root, 'agent-reconnect-required')
    def launcherChanged = agent && Jenkins.XSTREAM2.toXML(agent.launcher) != Jenkins.XSTREAM2.toXML(launcher)
    if (agent?.computer && (agent.computer.online || agent.computer.connecting) && (launcherChanged || keyChanged || pending.exists())) {
        pending.text = 'disconnect before applying agent changes\n'
        result.restart = true
        result.agentReconnect = true
        result.differences << 'Disconnect the agent using Jenkins CLI disconnect-node, then rerun setup to apply changes and connect'
        emit()
        return
    }
    if (keyChanged) {
        if (oldKey) credentials.remove(oldKey)
        credentials.add(key)
        provider.save()
    }
    if (!agent) {
        agent = new hudson.slaves.DumbSlave(v.GKEYLL_CI_SETUP_NODE_NAME, v.GKEYLL_CI_SETUP_WORK_DIR, launcher)
        agent.numExecutors = v.GKEYLL_CI_SETUP_EXECUTORS.toInteger()
        agent.labelString = v.TEAM_WORKSTATION_NODE_LABEL
        j.addNode(agent)
    }
    if (agent.remoteFS != v.GKEYLL_CI_SETUP_WORK_DIR) throw new IllegalStateException('Agent working directory is immutable')
    if (launcherChanged) agent.launcher = launcher
    agent.numExecutors = v.GKEYLL_CI_SETUP_EXECUTORS.toInteger()
    agent.labelString = v.TEAM_WORKSTATION_NODE_LABEL
    agent.nodeProperties.replaceBy([new hudson.slaves.EnvironmentVariablesNodeProperty([new hudson.slaves.EnvironmentVariablesNodeProperty.Entry('PATH', v.GKEYLL_CI_SETUP_TOOLCHAIN_PATH)])])
    j.updateNode(agent)
    if (!agent.computer.online) agent.computer.connect(false).get(90, java.util.concurrent.TimeUnit.SECONDS)
    if (!agent.computer.online) throw new IllegalStateException('Agent unavailable')
    pending.delete()
}
if (data.mode == 'team') {
    def ciRoot = new hudson.FilePath(agent.channel, v.GKEYLL_CI_ROOT)
    def identityFile = ciRoot.child('.gkeyll-ci-installation')
    if (identityFile.exists()) {
        if (identityFile.readToString().trim() != state.id) throw new IllegalStateException('Agent CI root identity mismatch')
    } else {
        if (ciRoot.exists() && !ciRoot.list().empty) throw new IllegalStateException('Agent CI root must be fresh')
        ciRoot.mkdirs()
        identityFile.write(state.id + '\n', 'UTF-8')
        identityFile.chmod(0600)
    }
}
def cacheFile = new hudson.FilePath(agent.channel, v.CI_JENKINS_READ_AUTH_FILE)
cacheFile.parent.mkdirs()
def cacheTemporary = cacheFile.parent.createTempFile('.gkeyll-auth-', '.tmp')
try {
    cacheTemporary.chmod(0600)
    cacheTemporary.write(readAuth + '\n', 'UTF-8')
    // No builds are active. Unlink the destination rather than truncating an
    // existing inode, so an unexpected hard link cannot corrupt another file.
    cacheFile.delete()
    cacheTemporary.renameTo(cacheFile)
} finally { cacheTemporary.delete() }
cacheFile.chmod(0600)
enter('job')
if (data.mode == 'team') {
    def job = oldJob ?: j.createProject(cls('org.jenkinsci.plugins.workflow.multibranch.WorkflowMultiBranchProject'), v.JENKINS_JOB)
    job.disabled = true
    def source = cls('org.jenkinsci.plugins.github_branch_source.GitHubSCMSource').newInstance('gkeyllorg', 'gkeyll')
    source.id = 'gkeyll-team-source'
    source.credentialsId = ''
    source.traits = [
        cls('org.jenkinsci.plugins.github_branch_source.BranchDiscoveryTrait').newInstance(1),
        cls('org.jenkinsci.plugins.github_branch_source.OriginPullRequestDiscoveryTrait').newInstance(2),
        cls('org.jenkinsci.plugins.github_branch_source.ForkPullRequestDiscoveryTrait').newInstance(2, cls('org.jenkinsci.plugins.github_branch_source.ForkPullRequestDiscoveryTrait$TrustNobody').newInstance()),
        cls('net.gleske.scmfilter.impl.trait.WildcardSCMHeadFilterTrait').newInstance('main', '')
    ]
    job.sourcesList.replaceBy([cls('jenkins.branch.BranchSource').newInstance(source)])
    def factory = cls('org.jenkinsci.plugins.inlinepipeline.InlineDefinitionBranchProjectFactory').newInstance()
    factory.markerFile = 'ci/jenkins/.team-workstation-marker'
    factory.script = data.teamBootstrap
    factory.sandbox = true
    job.projectFactory = factory
    job.addTrigger(cls('com.cloudbees.hudson.plugins.folder.computed.PeriodicFolderTrigger').newInstance(v.GKEYLL_CI_SETUP_SCAN_MINUTES + 'm'))
    def scanner = j.getItemByFullName(v.JENKINS_JOB + '-acknowledgments') ?: j.createProject(cls('org.jenkinsci.plugins.workflow.job.WorkflowJob'), v.JENKINS_JOB + '-acknowledgments')
    scanner.disabled = true
    [cls('org.jenkinsci.plugins.workflow.job.properties.DisableConcurrentBuildsJobProperty'), jenkins.model.BuildDiscarderProperty, cls('org.jenkinsci.plugins.workflow.job.properties.PipelineTriggersJobProperty')].each { type ->
        while (scanner.getProperty(type) != null) scanner.removeProperty(type)
    }
    scanner.definition = cls('org.jenkinsci.plugins.workflow.cps.CpsFlowDefinition').newInstance("withEnv(['CI_TEAM_ACK_SCAN=true']) {\n" + data.teamBootstrap + "\n}", true)
    scanner.addProperty(cls('org.jenkinsci.plugins.workflow.job.properties.DisableConcurrentBuildsJobProperty').newInstance())
    scanner.addProperty(new jenkins.model.BuildDiscarderProperty(new hudson.tasks.LogRotator(-1, 20, -1, 20)))
    def minutes = v.GKEYLL_CI_SETUP_SCAN_MINUTES.toInteger()
    if (!(minutes > 0 && ((minutes < 60 && 60 % minutes == 0) ||
        (minutes % 60 == 0 && minutes <= 1440 && 1440 % minutes == 0)))) {
        throw new IllegalArgumentException('Unsupported SCAN_MINUTES; use an interval that divides an hour or whole hours that divide a day.')
    }
    def interval = minutes < 60 ? "H/${minutes} * * * *" : "H H/${(int)(minutes / 60)} * * *"
    scanner.addProperty(cls('org.jenkinsci.plugins.workflow.job.properties.PipelineTriggersJobProperty').newInstance([new hudson.triggers.TimerTrigger(interval)]))
    scanner.save()
    job.save()
} else {
def ref = v.GKEYLL_CI_TRUSTED_REF
def refspec = '+' + ((ref ==~ /[0-9a-fA-F]{40}/) ? ref : 'refs/heads/' + ref) + ':refs/remotes/origin/trusted'
def remote = cls('hudson.plugins.git.UserRemoteConfig').newInstance('https://github.com/gkeyllorg/gkeyll.git', 'origin', refspec, null)
def branch = cls('hudson.plugins.git.BranchSpec').newInstance('refs/remotes/origin/trusted')
// The initial clone must create the same local ref that the branch spec selects.
def clone = cls('hudson.plugins.git.extensions.impl.CloneOption').newInstance(false, false, null, 10)
clone.honorRefspec = true
def scm = cls('hudson.plugins.git.GitSCM').newInstance([remote], [branch], null, null, [clone])
def job = oldJob ?: j.createProject(cls('org.jenkinsci.plugins.workflow.job.WorkflowJob'), v.JENKINS_JOB)
job.disabled = true
job.definition = cls('org.jenkinsci.plugins.workflow.cps.CpsScmFlowDefinition').newInstance(scm, 'ci/jenkins/jenkinsfile.' + (data.mode == 'slurm' ? 'slurm_cluster' : 'personal'))
def descriptions = data.mode == 'slurm' ? [
    'GitHub pull-request number. Set exactly one of CANDIDATE_PR or CANDIDATE_REF.',
    'Candidate branch name or full 40-character commit SHA. Requires BASELINE_REF.',
    'Baseline branch name or full 40-character commit SHA for CANDIDATE_REF runs.'
] : [
    'GitHub PR number; set this, or both reference fields.',
    'Candidate branch or full 40-character commit SHA.',
    'Baseline branch or full 40-character commit SHA.'
]
// Remove every old instance, including duplicates from interrupted/older reruns.
[ hudson.model.ParametersDefinitionProperty, cls('org.jenkinsci.plugins.workflow.job.properties.DisableConcurrentBuildsJobProperty'), jenkins.model.BuildDiscarderProperty ].each { type ->
    while (job.getProperty(type) != null) job.removeProperty(type)
}
def upload = cls('io.jenkins.plugins.file_parameters.Base64FileParameterDefinition').newInstance('GKEYLL_CI_OK2FAIL_FILE')
upload.description = 'Optional local acknowledgment file. Empty uploaded file acknowledges nothing; no upload uses GitHub comments.'
job.addProperty(new hudson.model.ParametersDefinitionProperty([
    upload,
    new hudson.model.TextParameterDefinition('GKEYLL_CI_OK2FAIL_SNAPSHOT', '', 'Reserved for frozen team-scan inputs; normally leave empty.'),
    new hudson.model.StringParameterDefinition('CANDIDATE_PR', '', descriptions[0], true),
    new hudson.model.StringParameterDefinition('CANDIDATE_REF', '', descriptions[1], true),
    new hudson.model.StringParameterDefinition('BASELINE_REF', '', descriptions[2], true),
    new hudson.model.BooleanParameterDefinition('ALLOW_BEHIND_CANDIDATE', false, 'Allow a candidate that does not contain the baseline commit.')
]))
job.addProperty(cls('org.jenkinsci.plugins.workflow.job.properties.DisableConcurrentBuildsJobProperty').newInstance())
job.addProperty(new jenkins.model.BuildDiscarderProperty(new hudson.tasks.LogRotator(-1, 20, -1, 20)))
job.save()
}
enter('verification')
if (githubReporting) verifyApp(credentials.find { it.id == credentialId })
// Validate node tool availability and restricted reader authorization.
def listener = hudson.model.TaskListener.NULL
def output = new ByteArrayOutputStream()
def exit = agent.createLauncher(listener).launch().cmds(['/bin/sh', '-c', 'command -v git && command -v python3 && command -v cmake']).envs([PATH: v.GKEYLL_CI_SETUP_TOOLCHAIN_PATH]).stdout(output).start().joinWithTimeout(30, java.util.concurrent.TimeUnit.SECONDS, listener)
if (exit != 0) throw new IllegalStateException('Agent toolchain validation failed')
def readerProbe = """
import base64, json, os, pwd, sys, urllib.request
url, auth_path, home, admin_path, agent_user = sys.argv[1:]
info = os.stat(auth_path)
assert info.st_uid == os.geteuid() and info.st_mode & 0o077 == 0
if agent_user:
    assert os.geteuid() != 0 and pwd.getpwuid(os.geteuid()).pw_name == agent_user
    assert not os.access(home + '/config.xml', os.R_OK)
    assert not os.access(admin_path, os.R_OK)
with open(auth_path) as stream:
    auth = stream.read().strip()
request = urllib.request.Request(url, headers={'Authorization': 'Basic ' + base64.b64encode(auth.encode()).decode()})
with urllib.request.urlopen(request, timeout=15) as response:
    json.load(response)
"""
def readUrl = v.CI_JENKINS_LOCAL_URL.replaceAll('/+$', '') + '/job/' + v.JENKINS_JOB + '/api/json?tree=name'
def readExit = agent.createLauncher(listener).launch().cmds(['python3', '-c', readerProbe, readUrl, v.CI_JENKINS_READ_AUTH_FILE, j.rootDir.absolutePath, v.JENKINS_CLI_AUTH_FILE, data.mode == 'team' ? v.GKEYLL_CI_SETUP_AGENT_USER : '']).envs([PATH: v.GKEYLL_CI_SETUP_TOOLCHAIN_PATH]).stdout(output).stderr(output).start().joinWithTimeout(30, java.util.concurrent.TimeUnit.SECONDS, listener)
if (readExit != 0) throw new IllegalStateException('Cache access or agent isolation verification failed')
def access = hudson.security.ACL.as2(readUser.impersonate2())
try {
    if (!j.hasPermission(Jenkins.READ) || j.hasPermission(Jenkins.ADMINISTER) || j.getItemByFullName(v.JENKINS_JOB).hasPermission(hudson.model.Item.BUILD)) throw new IllegalStateException('Cache-reader permissions invalid')
} finally { access.close() }
// Publish only after successful application. Jenkins is still quiet at this point.
new File(root, 'applied.json').text = JsonOutput.toJson(data)
def managed = j.getItemByFullName(v.JENKINS_JOB)
managed.disabled = false
managed.save()
def files = [j.configFile.file, managed.configFile.file, theme.configFile.file, provider.configFile.file, location.configFile.file]
if (data.mode == 'team') {
    files << new File(agent.rootDir, 'config.xml')
    def scanner = j.getItemByFullName(v.JENKINS_JOB + '-acknowledgments')
    scanner.disabled = false
    scanner.save()
    files << scanner.configFile.file
}
if (data.mode == 'slurm') files << new File(v.GKEYLL_CI_SLURM_OVERRIDES_FILE)
new File(root, 'plugin-inventory.json').text = JsonOutput.toJson(j.pluginManager.plugins.collectEntries { [(it.shortName):it.version] })
new File(root, 'manifest.json').text = JsonOutput.toJson(files.findAll { it.exists() }.collectEntries { file -> [(file.absolutePath): digest(file)] })
if (new File(root, 'maintenance-owned').exists() || state.phase != 'ready') {
    j.doCancelQuietDown()
    new File(root, 'maintenance-owned').delete()
}
new File(root, 'setup-in-progress').delete()
result.ready = true
emit()

} catch (Exception failure) {
    result.ready = false
    result.completed = completed
    result.differences << ('Failed ' + phase + ' (' + failure.class.simpleName + '); correct the inputs and rerun setup')
    emit()
}
} finally {
    try { applyLock?.release() } finally { applyChannel.close() }
}
