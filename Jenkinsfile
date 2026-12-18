// Optional example: CI on every push (lint + fast tests, no GPU) for a Jenkins multibranch job.
// Needs python3 on the agent; adjust the agent label to your setup.
pipeline {
    agent any
    environment {
        UV_LINK_MODE = 'copy'
    }
    options {
        timeout(time: 15, unit: 'MINUTES')
        buildDiscarder(logRotator(numToKeepStr: '20'))
        timestamps()
    }
    stages {
        stage('Setup uv') {
            steps {
                sh 'python3 -m venv .ci && .ci/bin/pip install --quiet uv'
                sh '.ci/bin/uv sync --frozen'
            }
        }
        stage('Lint') {
            steps {
                sh '.ci/bin/uv run ruff check .'
                sh '.ci/bin/uv run ruff format --check .'
            }
        }
        stage('Fast tests') {
            steps {
                sh '.ci/bin/uv run pytest -m "not gpu and not slow and not integration" --junitxml=reports/junit.xml'
            }
            post { always { junit allowEmptyResults: true, testResults: 'reports/junit.xml' } }
        }
    }
}
