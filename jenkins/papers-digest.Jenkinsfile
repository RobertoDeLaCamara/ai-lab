// Optional example: weekly papers digest as a Jenkins Pipeline job (Mondays ~08:00).
// Runs scripts/papers_digest.py and commits papers/inbox/YYYY-WW.md to main.
// Set GIT_CREDENTIALS_ID to a username/password (or token) credential that can push to the repo.
pipeline {
    agent any
    triggers { cron('H 8 * * 1') }
    parameters {
        booleanParam(name: 'DRY_RUN', defaultValue: false,
                     description: 'Print the digest to the console; write and commit nothing')
    }
    environment {
        GIT_CREDENTIALS_ID = 'papers-bot-git'
        UV_INSTALL_DIR = "${WORKSPACE}/.uv-bin"
        UV_CACHE_DIR = "${WORKSPACE}/.uv-cache"
    }
    options {
        timeout(time: 20, unit: 'MINUTES')
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '20'))
        timestamps()
    }
    stages {
        stage('Setup uv') {
            steps {
                sh '''
                    set -e
                    if [ ! -x "$UV_INSTALL_DIR/uv" ]; then
                        curl -LsSf https://astral.sh/uv/install.sh | env INSTALLER_NO_MODIFY_PATH=1 sh
                    fi
                    "$UV_INSTALL_DIR/uv" --version
                    "$UV_INSTALL_DIR/uv" sync --frozen --no-dev
                '''
            }
        }
        stage('Digest') {
            steps {
                sh """
                    "\$UV_INSTALL_DIR/uv" run --frozen --no-dev python scripts/papers_digest.py ${params.DRY_RUN ? '--dry-run' : ''}
                """
            }
        }
        stage('Commit') {
            when { expression { !params.DRY_RUN } }
            steps {
                withCredentials([usernamePassword(credentialsId: env.GIT_CREDENTIALS_ID,
                                                  usernameVariable: 'GIT_USER', passwordVariable: 'GIT_PASS')]) {
                    sh '''
                        set -e
                        git config user.name "ai-lab papers bot"
                        git config user.email "papers-bot@users.noreply.github.com"
                        git add papers/inbox/
                        if git diff --cached --quiet; then echo "no changes"; exit 0; fi
                        f=$(git diff --cached --name-only | head -1)
                        git commit -m "papers: digest $(basename "$f" .md)"
                        git -c credential.helper='!f() { echo "username=$GIT_USER"; echo "password=$GIT_PASS"; }; f' \
                            push origin HEAD:main
                    '''
                }
            }
        }
    }
    post { always { archiveArtifacts allowEmptyArchive: true, artifacts: 'papers/inbox/*.md' } }
}
