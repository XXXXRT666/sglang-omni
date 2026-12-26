#!/usr/bin/env bash
# fetch_cuda_linux.sh DIR: the parts of the CUDA Toolkit and cuDNN that the MLX build needs, from NVIDIA's redistributable archives, each checked against the SHA-256 of the manifest
set -euo pipefail
out="$1"; cuda=https://developer.download.nvidia.com/compute/cuda/redist; cudnn=https://developer.download.nvidia.com/compute/cudnn/redist
mkdir -p "$out"; cd "$out"
fetch() { # base url, manifest, component, key under linux-x86_64 or ""
  read -r path sum < <(python3 - "$2" "$3" "$4" <<'P'
import json, sys
entry = json.load(open(sys.argv[1]))[sys.argv[2]]["linux-x86_64"]
entry = entry[sys.argv[3]] if sys.argv[3] else entry
print(entry["relative_path"], entry["sha256"])
P
)
  curl -fsSL --retry 5 -o "$3.tar.xz" "$1/$path"
  echo "$sum  $3.tar.xz" | sha256sum -c --quiet
  if [[ "$3" == cuda_cudart ]]; then tar -xf "$3.tar.xz" --strip-components=1; else tar -xf "$3.tar.xz" --strip-components=1 --exclude='*.a'; fi
  rm "$3.tar.xz"; echo "fetched $3"
}
curl -fsSL -o cuda.json "$cuda/redistrib_13.0.2.json"
for name in cuda_nvcc cuda_crt cuda_cudart cuda_nvrtc cuda_nvtx cuda_cccl libnvvm libcublas libcufft libcusolver libcusparse libnvjitlink; do fetch "$cuda" cuda.json "$name" ""; done
curl -fsSL -o cudnn.json "$cudnn/redistrib_${CUDNN_VERSION:-9.23.2}.json"
fetch "$cudnn" cudnn.json cudnn cuda13
[[ -e lib64 ]] || ln -s lib lib64
bin/nvcc --version | tail -2; ls lib | head -80; du -sh .
