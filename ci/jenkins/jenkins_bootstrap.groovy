// Core-only initialization. Keep the controller secured even if setup fails.
import jenkins.model.Jenkins
import hudson.security.HudsonPrivateSecurityRealm
import hudson.security.FullControlOnceLoggedInAuthorizationStrategy
import jenkins.security.ApiTokenProperty
import jenkins.install.InstallState
import groovy.json.JsonSlurper

def j = Jenkins.get()
def root = new File(j.rootDir, 'gkeyll-ci')
def state = new JsonSlurper().parse(new File(root, 'state.json'))
if (state.phase == 'ready' && !new File(root, 'setup-in-progress').exists()) return
def boot = new JsonSlurper().parse(new File(root, 'bootstrap.json'))
j.doQuietDown()
j.numExecutors = 0
if (!(j.securityRealm instanceof HudsonPrivateSecurityRealm)) {
    throw new IllegalStateException('Unexpected security realm')
}
def auth = new FullControlOnceLoggedInAuthorizationStrategy()
auth.allowAnonymousRead = false
// Never replace an established matrix authorization strategy on restart.
if (j.authorizationStrategy instanceof FullControlOnceLoggedInAuthorizationStrategy) {
    j.authorizationStrategy = auth
}
def user = hudson.model.User.getById(boot.user, false)
def initialized = new File(root, 'auth-initialized')
if (initialized.exists() && user == null) throw new IllegalStateException('Administrator missing; authentication recovery required')
if (user == null) {
    user = j.securityRealm.createAccount(boot.user, new File(boot.password).text.trim())
}
def token = new File(boot.auth).text.trim().split(':', 2)[1]
def property = user.getProperty(ApiTokenProperty)
if (property.tokenStore.findMatchingToken(token) == null) {
    if (initialized.exists()) throw new IllegalStateException('Administrator token missing; authentication recovery required')
    property.tokenStore.addFixedNewToken('gkeyll-cli', token, null)
    user.save()
}
def marker = new File(root, 'auth-initialized.tmp')
marker.text = boot.user
java.nio.file.Files.move(marker.toPath(), initialized.toPath(), java.nio.file.StandardCopyOption.REPLACE_EXISTING, java.nio.file.StandardCopyOption.ATOMIC_MOVE)
j.installState = InstallState.INITIAL_SETUP_COMPLETED
j.save()
