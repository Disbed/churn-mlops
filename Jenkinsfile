pipeline {
    agent none

    triggers {
        pollSCM('H/5 * * * *')
    }

    environment {
        IMAGE_NAME = "churn-mlops-api"
    }

    stages {
        stage('Checkout') {
            agent any
            steps {
                checkout scm
            }
        }

        stage('Install & Lint') {
            agent { docker { image 'python:3.12-slim'; args '-u root' } }
            steps {
                sh '''
                    pip install --no-cache-dir -r requirements.txt -r requirements-dev.txt
                    ruff check .
                '''
            }
        }

        stage('Test') {
            agent { docker { image 'python:3.12-slim'; args '-u root' } }
            steps {
                sh '''
                    pip install --no-cache-dir -r requirements.txt -r requirements-dev.txt
                    python -m pytest tests/ -v --junitxml=test-results.xml
                '''
            }
            post { 
                always { 
                    sh 'chown -R 1000:1000 . || true'
                    junit 'test-results.xml' 
                } 
            }
        }

        stage('Build Image') {
            agent any
            steps {
                sh "docker build -t ${IMAGE_NAME}:${BUILD_NUMBER} -t ${IMAGE_NAME}:latest -f docker/Dockerfile ."
            }
        }

         stage('Smoke Test') {
            agent any
            steps {
                sh '''
                    docker rm -f churn_smoke_test || true
                    docker run -d --name churn_smoke_test ${IMAGE_NAME}:latest
                    for i in $(seq 1 15); do
                        sleep 2
                        docker exec churn_smoke_test python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" && break
                        if [ "$i" = "15" ]; then
                            echo "Smoke test failed: /health never became healthy"
                            docker logs churn_smoke_test
                            exit 1
                        fi
                    done
                '''
            }
            post { always { sh 'docker rm -f churn_smoke_test || true' } }
        }

        stage('Deploy (CD)') {
            agent any
            steps {
                withCredentials([usernamePassword(credentialsId: 'github-pat2', usernameVariable: 'GIT_USER', passwordVariable: 'GIT_PASS')]) {
                    sh '''
                        git config --global --add safe.directory "/home/gabriel/Área de Trabalho/Trabalho/MLOps"
                        cd "/home/gabriel/Área de Trabalho/Trabalho/MLOps"
                        git fetch https://${GIT_USER}:${GIT_PASS}@github.com/Disbed/churn-mlops.git main
                        git checkout main
                        git merge --ff-only FETCH_HEAD
                        docker compose -f docker-compose.yml up -d --build api
                    '''
                }
            }
        }
    }

    post {
        always { 
            node("") {
                sh 'docker system prune -f --filter "until=24h" || true' 
            }
        }  
    }
}