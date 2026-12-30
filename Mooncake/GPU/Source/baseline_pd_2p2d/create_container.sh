#!/usr/bin/env bash
set -euo pipefail

# Host-side launcher. Override these variables instead of editing the script.
IMAGE=${IMAGE:-flexmoe/mooncake:vllm0.9.1-mc0.3.6-20261101_064644}
CONTAINER_NAME=${CONTAINER_NAME:-mooncake-qwen25-2p2d}
HOST_WORKSPACE=${HOST_WORKSPACE:?Set HOST_WORKSPACE to the server workspace directory}
HOST_MODEL=${HOST_MODEL:?Set HOST_MODEL to the Qwen2.5-7B-Instruct snapshot directory}
HOST_GPU_IDS=${HOST_GPU_IDS:-0,1,2,3}
SECCOMP_UNCONFINED=${SECCOMP_UNCONFINED:-0}

for path in "$HOST_WORKSPACE" "$HOST_MODEL"; do
  if [[ ! -d "$path" ]]; then
    echo "Directory does not exist: $path" >&2
    exit 1
  fi
done

security_args=()
if [[ "$SECCOMP_UNCONFINED" == 1 ]]; then
  security_args+=(--security-opt seccomp=unconfined)
fi

docker run -d \
  --name "$CONTAINER_NAME" \
  --gpus "device=$HOST_GPU_IDS" \
  --network host \
  --ipc host \
  --ulimit memlock=-1:-1 \
  --ulimit stack=67108864:67108864 \
  "${security_args[@]}" \
  -e OMP_NUM_THREADS=4 \
  -e OPENBLAS_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=4 \
  -v "$HOST_WORKSPACE:/workspace" \
  -v "$HOST_MODEL:/models/Qwen2.5-7B-Instruct-snapshot:ro" \
  -w /workspace \
  "$IMAGE" sleep infinity

echo "Created $CONTAINER_NAME with host GPUs $HOST_GPU_IDS"

