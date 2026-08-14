#!/bin/bash
# Fail the deployment if the container never becomes healthy, instead of
# reporting success on a broken release (the original had no validation hook).
set -euo pipefail
for i in $(seq 1 24); do
  if curl -sf http://localhost:8000/_stcore/health > /dev/null; then
    echo "healthy after ${i} attempts"; exit 0
  fi
  sleep 5
done
echo "service failed health check"; exit 1
