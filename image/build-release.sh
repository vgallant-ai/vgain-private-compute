#!/bin/bash
# Build the VGAIN Private Compute replica image on the build host.
#   build-release.sh <release name>      e.g. vpc-2026.12.05-1
# Steps: take vllm-cc-fixes.patch's file from the pinned vLLM image and patch
# it; add the profile, the terminator and the GPU helper; build on the vLLM
# image; check that, among the Python packages, only the patched file differs
# from the vLLM image; push; print the digest.
set -euo pipefail
REL=${1:?release name}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE")
PROFILE=$HERE/profile                         # the serving profile, committed with the source
CACHE=${CACHE:-}                             # optional kernel caches harvested from a twin run
OUT=${OUT:-$HOME/vpc-release/$REL}
REG=${REG:?set REG to the image repository to push to, e.g. ghcr.io/vgallant-ai/vpc-replica}
# The vLLM project's Qwen4 image (vLLM f247de72b, CUDA 13.2, Python 3.14), by digest.
BASE=${BASE:-docker.io/vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae}
SP=/usr/local/lib/python3.14/dist-packages
FIX=vllm/v1/conf_compute_utils.py              # the one file vllm-cc-fixes.patch changes
# Exactly the Go that go.mod names (golang.org/dl installs it under ~/sdk).
GOV=go$(sed -n 's/^go //p' "$REPO/go.mod")
export DOCKER_HOST=${DOCKER_HOST:-unix:///run/user/$(id -u)/docker.sock} PATH=$HOME/sdk/$GOV/bin:$HOME/bin:/usr/local/go/bin:$PATH
[ "$(go env GOVERSION)" = "$GOV" ] || { echo "need $GOV, as go.mod says (go install golang.org/dl/$GOV@latest && $GOV download)"; exit 1; }

# The source must be committed: its commit goes into the image, and the Go
# binary must rebuild byte for byte from it (docs/REPRODUCE.md).
[ -z "$(cd "$REPO" && git status --porcelain -- cmd internal image go.mod go.sum)" ] || { echo "commit the source first"; exit 1; }

R=$OUT/rootfs
rm -rf "$OUT"; mkdir -p "$R/opt/vpc/bin" "$R/opt/vpc/profile"
docker pull -q "$BASE" >/dev/null
echo "== apply the reviewed fix to the vLLM image's own file"
c=$(docker create "$BASE"); trap 'docker rm "$c" >/dev/null 2>&1 || true' EXIT
docker cp "$c:$SP/$FIX" "$OUT/conf_compute_utils.py"
docker rm "$c" >/dev/null; trap - EXIT
patch --no-backup-if-mismatch "$OUT/conf_compute_utils.py" < "$HERE/vllm-cc-fixes.patch"
chmod 644 "$OUT/conf_compute_utils.py"
echo "== profile, terminator, helper"
cp "$PROFILE/serve.sh" "$R/opt/vpc/profile/"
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
echo "== check: the Python packages equal the vLLM image's, except the patched file"
chk() { docker run --rm --network none --entrypoint python3 -v "$HERE/record_check.py:/x/record_check.py:ro" "$1" -I /x/record_check.py "$SP" | sort; }
chk "$BASE" > "$OUT/record_check.base"
chk "$REG:$REL" > "$OUT/record_check.out"
dif=$(diff "$OUT/record_check.base" "$OUT/record_check.out" | grep '^[<>]' || true)
want="> MOD $(grep -o '^MOD [^ ]*vllm-[^ ]*dist-info' "$OUT/record_check.out" | head -1 | cut -d' ' -f2) $FIX"
[ "$dif" = "$want" ] || { echo "UNEXPECTED DIFFERENCES:"; echo "$dif"; exit 1; }
echo "vLLM image: changed or missing files vs RECORD: $(grep -c '^MOD\|^MISSING' "$OUT/record_check.base" || true)"
docker run --rm --network none --entrypoint python3 "$REG:$REL" -I -c "import pynvml, vllm; print('imports ok', vllm.__version__)"
docker run --rm --network none --entrypoint bash "$REG:$REL" -c 'veritysetup --version; dmsetup --version | head -1'
docker push "$REG:$REL" | tail -2
docker image inspect "$REG:$REL" --format '{{index .RepoDigests 0}}' | tee "$OUT/IMAGE"
