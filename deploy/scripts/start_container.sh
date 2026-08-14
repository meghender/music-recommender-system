#!/bin/bash
set -euo pipefail
: "${ECR_REGISTRY:?ECR_REGISTRY not set}"
aws ecr get-login-password --region ap-south-1 | docker login --username AWS --password-stdin "$ECR_REGISTRY"
docker pull "$ECR_REGISTRY/resonance-recsys:latest"
docker run -d --name resonance --restart unless-stopped -p 8000:8000 "$ECR_REGISTRY/resonance-recsys:latest"
