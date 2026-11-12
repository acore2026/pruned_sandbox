#!/usr/bin/env bash
# Build in an isolated context containing sources, models and release-meta/files.json.
set -euo pipefail
arch=${1:?Usage: build-image.sh amd64-or-arm64 CONTEXT BASE_IMAGE}
context=${2:?context required}
base=${3:?architecture-specific base image required}
case "$arch" in amd64|arm64);; *) echo 'Unsupported architecture' >&2; exit 2;; esac
[[ $(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$base") == "linux/$arch" ]]
revision=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["commit"])' "$context/release-meta/source.json")
docker buildx build --platform "linux/$arch" --network none --pull=false \
 --build-arg "BASE_IMAGE=$base" --build-arg "SOURCE_REVISION=$revision" --build-arg RELEASE_VERSION=20261111 \
 -f "$context/deploy/release/Dockerfile" -t "pruned-sandbox:20261111-$arch" --load "$context"
