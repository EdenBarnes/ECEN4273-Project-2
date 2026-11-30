pipeline {
    agent { label 'python' }

    options {
        timestamps()
        timeout(time: 30, unit: 'MINUTES')
        disableConcurrentBuilds(abortPrevious: true)
        buildDiscarder(logRotator(numToKeepStr: '20'))
    }

    environment {
        PIP_DISABLE_PIP_VERSION_CHECK = '1'
        VENV = "${WORKSPACE}/.venv"
    }

    stages {
        stage('Setup') {
            steps {
                sh '''
                    python3 -m venv "$VENV"
                    . "$VENV/bin/activate"
                    # CPU-only PyTorch keeps the CI install small; no GPU is needed for tests
                    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
                    pip install -r requirements-dev.txt
                '''
            }
        }
        stage('Unit tests') {
            steps {
                sh '''
                    . "$VENV/bin/activate"
                    mkdir -p reports
                    python -m pytest -m "not integration" --junitxml=reports/unit.xml
                '''
            }
        }
        stage('Integration tests') {
            steps {
                sh '''
                    . "$VENV/bin/activate"
                    python -m pytest -m integration -rs --junitxml=reports/integration.xml
                '''
            }
        }
        stage('Documentation') {
            steps {
                sh '''
                    . "$VENV/bin/activate"
                    python generate_docs.py --out docs/api
                '''
                archiveArtifacts artifacts: 'docs/api/*.html', fingerprint: true
            }
        }
    }

    post {
        always {
            junit allowEmptyResults: true, testResults: 'reports/*.xml'
        }
    }
}
