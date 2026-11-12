#!/usr/bin/env bash
set -euo pipefail
arch=${1:?amd64 or arm64}
root=${2:?release working directory}
case "$arch" in amd64|arm64);; *) echo 'Unsupported architecture' >&2; exit 2;; esac
root=$(cd -- "$root" && pwd)
tools_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
image="pruned-sandbox:20261111-$arch"
output="$root/validation-$arch"
mkdir -p "$output"
rm -f "$output/PASSED"
# Tests may communicate locally, but must have no external network access.
[[ $(docker network inspect --format '{{.Internal}}' pruned-release-validation-20261111) == true ]] || {
 echo 'Create the validation network with docker network create --internal pruned-release-validation-20261111' >&2
 exit 1
}
common=(--rm --platform "linux/$arch" --network none --cpus 6 --memory 16g -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 -v "$tools_dir:/verification:ro")
docker image inspect "$image" > "$output/image-inspect.json"
[[ $(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$image") == "linux/$arch" ]]
docker run "${common[@]}" --entrypoint /opt/venv/bin/python "$image" /verification/verify_runtime.py --arch "$arch" > "$output/runtime.log" 2>&1
docker run --rm --platform "linux/$arch" --network pruned-release-validation-20261111 --cpus 6 --memory 16g \
 -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 \
 -v "$root/context/tests:/app/tests:ro" -v "$root/context/deploy:/app/deploy:ro" \
 -v "$root/context/Dockerfile:/app/Dockerfile:ro" -v "$root/context/docker-compose.yml:/app/docker-compose.yml:ro" \
 -v "$root/test-wheels:/test-wheels:ro" --entrypoint /bin/bash "$image" -c \
 '/opt/venv/bin/python -m pip install --no-index --find-links /test-wheels --target /tmp/testdeps pytest pytest-asyncio && PYTHONPATH=/tmp/testdeps:/app /opt/venv/bin/python -m pytest -q -p no:cacheprovider tests' > "$output/tests.log" 2>&1
docker run "${common[@]}" --entrypoint /opt/venv/bin/python "$image" -m pip freeze > "$output/requirements-resolved.txt"
name="pruned-release-health-$arch-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$name" --platform "linux/$arch" --network none --cpus 4 --memory 6g \
 -e ASR_ENABLED=0 -e YOLO_ENABLED=0 -e INTENT_BACKEND=rules \
 -e ASR_HOST=0.0.0.0 -e INTENT_HOST=127.0.0.1 -e VIDEO_HOST=0.0.0.0 \
 -e SANDBOX_MANAGEMENT_HOST=0.0.0.0 -e SANDBOX_MANAGEMENT_PORT=28501 -e SANDBOX_USER_PORT=28502 \
 -e SANDBOX_ASR_URL=http://127.0.0.1:9005/api/v1/transcribe \
 -e FREE6GC_COMPUTING_SANDBOX_MANAGEMENT_TOKEN=isolated-release-test \
 -v "$tools_dir:/verification:ro" "$image" > "$output/health-container-id"
docker exec "$name" /opt/venv/bin/python /verification/healthcheck.py > "$output/health.json.log" 2>&1
docker logs "$name" > "$output/service.log" 2>&1
docker rm -f "$name" >/dev/null
trap - EXIT
if [[ $arch == amd64 ]]; then
 gpu=(--gpus all)
 if [[ -e /dev/dxg ]]; then gpu+=(--device /dev/dxg); fi
 docker run "${common[@]}" "${gpu[@]}" --entrypoint /opt/venv/bin/python "$image" /verification/verify_runtime.py --arch "$arch" --gpu > "$output/gpu.log" 2>&1
fi
printf '%s\n' "VALIDATION_PASSED linux/$arch" | tee "$output/PASSED"
