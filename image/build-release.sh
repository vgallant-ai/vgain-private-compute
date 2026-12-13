#!/bin/bash
# Build the VGAIN Private Compute replica image on the build host.
#   build-release.sh <release name>      e.g. vpc-2026.12.05-1
# Steps: build the software disk (the vLLM image's /usr/local with the
# reviewed HiSparse patch, sealed with dm-verity: build-software.sh) and check that,
# among its Python packages, only the patched files differ from the vLLM
# image's; add the profile, the terminator and the GPU helper; build on the
# vLLM image with /usr/local emptied and flatten it into one layer with the
# same configuration; check its files against the vLLM image's; push; print
# the digest and the disk's root hash.
set -euo pipefail
REL=${1:?release name}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE")
PROFILE=$HERE/profile                         # the serving profile, committed with the source
CACHE=${CACHE:-}                             # optional kernel caches harvested from a twin run
OUT=${OUT:-$HOME/vpc-release/$REL}
REG=${REG:?set REG to the image repository to push to, e.g. ghcr.io/vgallant-ai/vpc-replica}
# The vLLM project's nightly image of vLLM 5a571ad7f7 (13 Dec 2026, CUDA 13.2, Python 3.14; linux/amd64), by digest.
# It serves Qwen4 natively and carries the conf_compute_utils fix the old cc-fixes patch made.
BASE=${BASE:-docker.io/vllm/vllm-openai@sha256:6bfdfb6c6b486eb3dc449974f8bd6ec8e80a91ec927467efe23b4979639e0720}
SP=/usr/local/lib/python3.14/dist-packages
# The files the patch changes, the two files the HiSparse change adds, and the plugins (image/plugins).
FIXES="vllm/platforms/cuda.py vllm/v1/core/block_pool.py vllm/v1/hisparse/runtime.py vllm/v1/worker/gpu/cudagraph_utils.py"
ADDED="vllm/v1/hisparse/cc_backend.py vllm/v1/hisparse/cc_graph.py $(cd "$HERE/plugins" && find . -name '*.py' | sed 's|^\./||' | sort | tr '\n' ' ')"
# The plugins' minimal .dist-info directories carry no RECORD (record_check.py reports them as NORECORD).
NORECORD="$(cd "$HERE/plugins" && ls -d *.dist-info | tr '\n' ' ')"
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
echo "== software disk"
BASE=$BASE "$HERE/build-software.sh" "$OUT/sw"
echo "== check: the disk's Python packages equal the vLLM image's, except the patched files"
c=$(docker create "$BASE" true); trap 'docker rm "$c" >/dev/null 2>&1 || true' EXIT
# All of /usr/local, as on the disk: package records also name files outside
# dist-packages (the scripts in bin/).
docker export "$c" | tar -x -C "$OUT" usr/local
docker rm "$c" >/dev/null; trap - EXIT
python3 -I "$HERE/record_check.py" "$OUT$SP" | sort > "$OUT/record_check.base"
python3 -I "$HERE/record_check.py" "$OUT/sw/usr-local/lib/python3.14/dist-packages" | sort > "$OUT/record_check.out"
chmod -R u+w "$OUT/usr"; rm -rf "$OUT/usr"
dif=$(diff "$OUT/record_check.base" "$OUT/record_check.out" | grep '^[<>]' | sort || true)
dist=$(grep -o '^MOD [^ ]*vllm-[^ ]*dist-info' "$OUT/record_check.out" | head -1 | cut -d' ' -f2)
want=$( { for f in $FIXES; do echo "> MOD $dist $f"; done; for f in $ADDED; do echo "> EXTRA $f"; done; for d in $NORECORD; do echo "> NORECORD $d"; done; } | sort)
[ "$dif" = "$want" ] || { echo "UNEXPECTED DIFFERENCES:"; echo "$dif"; exit 1; }
echo "vLLM image: changed or missing files vs RECORD: $(grep -c '^MOD\|^MISSING' "$OUT/record_check.base" || true)"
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
docker build --build-arg BASE="$BASE" -t "$REG:$REL-stage" "$OUT"
# One layer, same configuration: the environment, labels and working
# directory of the vLLM image, plus the Dockerfile's entry point and
# PYTHONDONTWRITEBYTECODE.
STAGE=$(docker image inspect "$REG:$REL-stage" --format '{{.Id}}')
python3 -I - "$REG:$REL-stage" > "$OUT/Dockerfile.flat" <<'PY'
import json, subprocess, sys
c = json.loads(subprocess.check_output(["docker", "image", "inspect", sys.argv[1], "--format", "{{json .Config}}"]))
q = lambda v: json.dumps(v)
print("FROM scratch")
print(f"COPY --from={sys.argv[1]} / /")
for e in c.get("Env") or []:
    k, v = e.split("=", 1)
    print(f"ENV {k}={q(v)}")
for k, v in sorted((c.get("Labels") or {}).items()):
    print(f"LABEL {q(k)}={q(v)}")
print(f"WORKDIR {c['WorkingDir']}")
print(f"ENTRYPOINT {q(c['Entrypoint'])}")
PY
docker build -t "$REG:$REL" -f "$OUT/Dockerfile.flat" "$OUT/rootfs"
cfg() { docker image inspect "$1" --format '{{json .Config.Env}} {{json .Config.Labels}} {{.Config.WorkingDir}} {{json .Config.Entrypoint}} {{json .Config.Cmd}} {{len .RootFS.Layers}}'; }
cfg "$REG:$REL-stage" | sed 's/ [0-9]*$//' > "$OUT/config.stage"; cfg "$REG:$REL" > "$OUT/config.flat"
[ "$(cat "$OUT/config.stage") 1" = "$(cat "$OUT/config.flat")" ] || { echo "CONFIG DIFFERS"; diff "$OUT/config.stage" "$OUT/config.flat"; exit 1; }
echo "== check: the image's files equal the vLLM image's, except /usr/local, /opt/vpc and the two packages"
ex() { local c; c=$(docker create "$1" true); docker export "$c" > "$2"; docker rm "$c" >/dev/null; }
ex "$BASE" "$OUT/base.tar"; ex "$REG:$REL" "$OUT/image.tar"
python3 -I "$HERE/layer_check.py" "$OUT/base.tar" "$OUT/image.tar" | tee "$OUT/layer_check.out"
rm -f "$OUT/base.tar" "$OUT/image.tar"
docker run --rm --network none --entrypoint bash "$REG:$REL" -c 'veritysetup --version; dmsetup --version | head -1; [ -z "$(ls -A /usr/local)" ] && echo "/usr/local empty"'
docker image rm "$REG:$REL-stage" >/dev/null
docker push "$REG:$REL" | tail -2
docker image inspect "$REG:$REL" --format '{{index .RepoDigests 0}}' | tee "$OUT/IMAGE"
cat "$OUT/sw/SOFTWARE"
