#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
expected=$(cat PLATFORM)
case $(uname -m) in x86_64) actual=linux/amd64;; aarch64|arm64) actual=linux/arm64;; *) echo 'Unsupported host architecture' >&2; exit 1;; esac
[[ $expected == "$actual" ]] || { echo "Package is $expected; host is $actual" >&2; exit 1; }
sha256sum --quiet -c SHA256SUMS
docker load --platform "$expected" -i images/images.tar.gz
image=$(cat images.txt)
[[ $(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$image") == "$expected" ]]
python3 bin/verify-image.py
echo 'Image loaded and verified. Configure sandbox.env before starting.'
