#!/bin/bash
# VGAIN Private Compute replica entry point (runs inside the GPU enclave).
#  1. Opens the software disk (CUDA, Python, vLLM; mounted at /usr/local) and
#     the Modelwrap model and drafter disks with dm-verity: every block read is checked
#     against the root hash in this container's spec, which initdata measures.
#  2. Points every compiler/kernel cache at enclave memory, seeded from the
#     caches built into this image, if any (never the host's disks).
#  3. Refuses to start unless the GPU is in CC mode `on` (not off, devtools
#     or ppcie), so no replica of this release ever serves with it otherwise.
#  4. Runs the terminator, which runs vLLM (serve.sh) as its child.
set -euo pipefail
# Kubernetes adds service-link variables (FOO_SERVICE_HOST, FOO_PORT=tcp://…)
# for every Service in the namespace, and the agent policy lets that shape
# through. Nothing here uses them, and a Service named after a variable the
# engine reads (a Service "vllm" sets VLLM_PORT) would change it: drop them all.
while IFS= read -r v; do
  case "$v" in
    KUBERNETES_*|*_SERVICE_HOST|*_SERVICE_PORT|*_SERVICE_PORT_*|*_PORT|*_PORT_[0-9]*) unset "$v" ;;
  esac
done < <(compgen -e)
: "${VPC_SW_ROOTHASH:?}" "${VPC_SW_HASHOFFSET:?}" "${VPC_MAIN_ROOTHASH:?}" "${VPC_MAIN_HASHOFFSET:?}"
: "${VPC_DRAFT_ROOTHASH:?}" "${VPC_DRAFT_HASHOFFSET:?}"
export DM_DISABLE_UDEV=1
if [ ! -e /dev/mapper/control ]; then
  m=$(awk '$2=="device-mapper"{print $1}' /proc/misc)
  mkdir -p /dev/mapper && mknod /dev/mapper/control c 10 "$m"
fi
openv() { # device name roothash hashoffset mountpoint
  veritysetup open "$1" "$2" "$1" "$3" --hash-offset="$4"
  mkdir -p "$5"
  mount -t erofs -o ro "/dev/mapper/$2" "$5"
  echo "verity: $1 -> $5 root ${3:0:16}… $(veritysetup status "$2" | awk '/status:/{print $2}')"
}
# The software first: nothing under /usr/local exists until it is mounted.
openv /dev/vpc-sw vpcsw "$VPC_SW_ROOTHASH" "$VPC_SW_HASHOFFSET" /usr/local
ldconfig
openv /dev/vpc-main vpcmain "$VPC_MAIN_ROOTHASH" "$VPC_MAIN_HASHOFFSET" /m/main
openv /dev/vpc-draft vpcdraft "$VPC_DRAFT_ROOTHASH" "$VPC_DRAFT_HASHOFFSET" /m/draft
# vLLM's processes share inputs through /dev/shm (enclave memory); size it as
# in the enclave check of 5 Dec 2026. tmpfs takes memory only as it is used.
mount -o remount,size=64G /dev/shm

C=/tmp/vpc-cache
mkdir -p "$C" /tmp/vpc-home
[ -d /opt/vpc/cache ] && cp -a /opt/vpc/cache/. "$C"/
export HOME=/tmp/vpc-home XDG_CACHE_HOME=$C TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor \
  VLLM_CACHE_ROOT=$C/vllm FLASHINFER_WORKSPACE_BASE=$C TILELANG_CACHE_DIR=$C/tilelang TVM_CACHE_DIR=$C/tvm \
  CUDA_CACHE_PATH=$C/nv HF_HOME=$C/hf-empty

export GPU=0 HOST=127.0.0.1 PORT=8000 MODEL=/m/main DRAFT=/m/draft
export VPC_ENGINE=http://127.0.0.1:8000
export VPC_ENGINE_CMD=/opt/vpc/profile/serve.sh
export VPC_GPU_HELPER="/usr/bin/python3 -I /opt/vpc/gpu_evidence.py"
$VPC_GPU_HELPER --check || { echo "entrypoint: the GPU is not in CC mode on; not starting"; exit 1; }
exec /opt/vpc/bin/vpc-term
