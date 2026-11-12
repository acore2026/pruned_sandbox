#!/usr/bin/env bash
set -euo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --wsl ) ]]; then
 echo 'Usage: bin/start.sh [--wsl]' >&2; exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ -f sandbox.env ]] || { echo 'Copy sandbox.env.example to sandbox.env and set VIDEO_PUBLIC_IP and management token.' >&2; exit 1; }
# Parse configuration with Compose, never source it as shell code.
export SANDBOX_IMAGE=$(cat images.txt)
export SANDBOX_PLATFORM=$(cat PLATFORM)
python3 bin/verify-image.py
args=(--env-file sandbox.env -f compose.yml)
if [[ ${1:-} == --wsl ]]; then args+=(-f compose.wsl.yml); elif [[ $# != 0 ]]; then echo 'Usage: bin/start.sh [--wsl]' >&2; exit 2; fi
docker compose "${args[@]}" config --quiet
docker compose "${args[@]}" up -d --no-build --pull never
