#!/bin/bash
# Build the VGAIN Private Compute replica image on the build host.
#   build-release.sh <release name>      e.g. vpc-2026.12.03-1
# Steps: copy the vLLM venv; put every package back to its wheel's bytes
# (RECORD-checked); apply only vllm-cc-fixes.patch; check the result; add the
# profile, the terminator and the GPU helper; build; push; print the digest.
set -euo pipefail
REL=${1:?release name}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE")
SRC_VENV=${SRC_VENV:-$HOME/qwen38-bench/venv}
PY=${PY:-$HOME/.local/share/uv/python/cpython-3.12.14-linux-x86_64-gnu}
PROFILE=$HERE/profile                         # the serving profile, committed with the source
WHEELS=${WHEELS:-$HOME/vpc-release/wheels}
CACHE=${CACHE:-}                             # optional kernel caches harvested from the twin run
OUT=${OUT:-$HOME/vpc-release/$REL}
REG=${REG:?set REG to the image repository to push to, e.g. ghcr.io/vgallant-ai/vpc-replica}
BASE=${BASE:-ubuntu:noble-20260917@sha256:534baea6a22c03a63003dbc8dbe78fe34bc0d7e595d9a9dc9834884ff530eb55}
# Exactly the Go that go.mod names (golang.org/dl installs it under ~/sdk).
GOV=go$(sed -n 's/^go //p' "$REPO/go.mod")
export DOCKER_HOST=${DOCKER_HOST:-unix:///run/user/$(id -u)/docker.sock} PATH=$HOME/sdk/$GOV/bin:$HOME/bin:/usr/local/go/bin:$PATH
[ "$(go env GOVERSION)" = "$GOV" ] || { echo "need $GOV, as go.mod says (go install golang.org/dl/$GOV@latest && $GOV download)"; exit 1; }

# The source must be committed: its commit goes into the image, and the Go
# binary must rebuild byte for byte from it (docs/REPRODUCE.md).
[ -z "$(cd "$REPO" && git status --porcelain -- cmd internal image go.mod go.sum)" ] || { echo "commit the source first"; exit 1; }


R=$OUT/rootfs; V=$R/home/ubuntu/qwen38-bench/venv; SP=$V/lib/python3.12/site-packages
rm -rf "$OUT"; mkdir -p "$R/home/ubuntu/qwen38-bench" "$R/home/ubuntu/.local/share/uv/python" "$R/opt/vpc/bin" "$R/opt/vpc/profile/site"
echo "== copy venv and Python"
cp -a "$SRC_VENV" "$V"
cp -a "$PY" "$R/home/ubuntu/.local/share/uv/python/"
ln -s "$(basename "$PY")" "$R/home/ubuntu/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu"
echo "== restore stock packages"
"$V/bin/python" -I "$HERE/restore_stock.py" "$SP" "$WHEELS" | tee "$OUT/restore.log"
echo "== apply the reviewed fixes"
(cd "$SP/vllm" && patch -p0 --no-backup-if-mismatch < "$HERE/vllm-cc-fixes.patch")
echo "== check: only the patched files (and the 2 upstream-stale PyNvVideoCodec libraries) may differ from RECORD"
"$V/bin/python" -I "$HERE/record_check.py" "$SP" | tee "$OUT/record_check.out"
want=$'MOD pynvvideocodec-2.0.4.dist-info PyNvVideoCodec/PyNvVideoCodec_121.cpython-312-x86_64-linux-gnu.so\nMOD pynvvideocodec-2.0.4.dist-info PyNvVideoCodec/PyNvVideoCodec_130.cpython-312-x86_64-linux-gnu.so\nMOD vllm-0.34.0rc1.dev778+g95be27ae6.dist-info vllm/v1/conf_compute_utils.py\nMOD vllm-0.34.0rc1.dev778+g95be27ae6.dist-info vllm/v1/kv_offload/cpu/gpu_worker.py\nMOD vllm-0.34.0rc1.dev778+g95be27ae6.dist-info vllm/v1/kv_offload/cpu/spec.py\nEXTRA _virtualenv.py'
[ "$(sort "$OUT/record_check.out")" = "$(echo "$want" | sort)" ] || { echo "UNEXPECTED DIFFERENCES"; exit 1; }
"$V/bin/python" -I -c "import pynvml, vllm; print('imports ok', vllm.__version__)"
echo "== bytecode (checked-hash: tied to source bytes, not times)"
"$V/bin/python" -I -m compileall -q -j 16 --invalidation-mode checked-hash "$SP" >/dev/null || true
echo "== profile, CUDA home, terminator, helper"
cp "$PROFILE/serve.sh" "$PROFILE/v4v.py" "$R/opt/vpc/profile/"
cp "$PROFILE"/site/*.py "$R/opt/vpc/profile/site/"
mkdir -p "$R/opt/vpc/cudahome/lib64"            # CUDA_HOME for JIT: symlinks into the venv's NVIDIA wheels
while read -r link target; do ln -s "$target" "$R/opt/vpc/cudahome/$link"; done < "$HERE/cudahome.links"
# No known vulnerability the code can reach (Go vulnerability database).
(cd "$REPO" && "$HERE/vulncheck.sh" ./cmd/vpc-term)
(cd "$REPO" && CGO_ENABLED=0 go build -trimpath -buildvcs=false -ldflags "-s -w -buildid=" -o "$R/opt/vpc/bin/vpc-term" ./cmd/vpc-term)
sha256sum "$R/opt/vpc/bin/vpc-term" | tee "$OUT/BINARY.sha256"
cp "$HERE/gpu_evidence.py" "$HERE/entrypoint.sh" "$R/opt/vpc/"
[ -n "$CACHE" ] && cp -a "$CACHE" "$R/opt/vpc/cache"
chmod -R go-w "$R/opt/vpc"
cp "$HERE/Dockerfile" "$OUT/"
(cd "$REPO" && git rev-parse HEAD) > "$R/opt/vpc/SOURCE_COMMIT"
echo "$REL" > "$R/opt/vpc/RELEASE"
echo "== build"
docker build --build-arg BASE="$BASE" -t "$REG:$REL" "$OUT"
docker push "$REG:$REL" | tail -2
docker image inspect "$REG:$REL" --format '{{index .RepoDigests 0}}' | tee "$OUT/IMAGE"
