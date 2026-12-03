#!/bin/bash
# Build the Trustee front image (vpc-trustee) on the build host.
#   build-trustee.sh <release name>      e.g. vpct-2026.12.03-1
# The source must be committed: the commit goes into the image.
set -euo pipefail
REL=${1:?release name}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE")
OUT=${OUT:-$HOME/vpc-release/$REL}
REG=${REG:?set REG to the image repository to push to, e.g. ghcr.io/vgallant-ai/vpc-trustee}
BASE=${BASE:-gcr.io/distroless/static-debian12:nonroot@sha256:afa5c872c891853ca7fcf1f12c3edb23f7eeef36189728842dd51042ff57f7ab}
# Exactly the Go that go.mod names (golang.org/dl installs it under ~/sdk).
GOV=go$(sed -n 's/^go //p' "$REPO/go.mod")
export DOCKER_HOST=${DOCKER_HOST:-unix:///run/user/$(id -u)/docker.sock} PATH=$HOME/sdk/$GOV/bin:$HOME/bin:/usr/local/go/bin:$PATH
[ "$(go env GOVERSION)" = "$GOV" ] || { echo "need $GOV, as go.mod says (go install golang.org/dl/$GOV@latest && $GOV download)"; exit 1; }
cd "$REPO"
[ -z "$(git status --porcelain -- cmd internal go.mod go.sum)" ] || { echo "commit the source first"; exit 1; }
# No known vulnerability the code can reach (Go vulnerability database).
"$HERE/vulncheck.sh" ./cmd/vpc-trustee
R=$OUT/rootfs; rm -rf "$OUT"; mkdir -p "$R/opt/vpc/bin"
CGO_ENABLED=0 go build -trimpath -buildvcs=false -ldflags "-s -w -buildid=" -o "$R/opt/vpc/bin/vpc-trustee" ./cmd/vpc-trustee
git rev-parse HEAD > "$R/opt/vpc/SOURCE_COMMIT"
echo "$REL" > "$R/opt/vpc/RELEASE"
sha256sum "$R/opt/vpc/bin/vpc-trustee" | tee "$OUT/BINARY.sha256"
cp "$HERE/Dockerfile.trustee" "$OUT/Dockerfile"
docker build --build-arg BASE="$BASE" -t "$REG:$REL" "$OUT"
docker push "$REG:$REL" | tail -2
docker image inspect "$REG:$REL" --format '{{index .RepoDigests 0}}' | tee "$OUT/IMAGE"
