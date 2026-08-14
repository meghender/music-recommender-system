#!/bin/bash
set -euo pipefail
command -v docker >/dev/null || { apt-get update && apt-get install -y docker.io; }
systemctl enable --now docker
