#!/bin/bash
# Build the replica's software disk: the vLLM image's /usr/local (CUDA, Python
# packages, vLLM) with the two reviewed vLLM patches, the prompt-step kernels
# and their vLLM plugins (image/kernels, image/plugins), as a read-only EROFS image
# sealed with dm-verity. The enclave mounts it at /usr/local after checking it
# against the root hash in its measured policy, the way it mounts the model
# disk, so the software is read from disk on demand instead of being held in
# enclave memory with the container image.
#   build-software.sh <out dir>          (BASE: the vLLM image, by digest)
# Writes <out dir>/software.img and <out dir>/SOFTWARE (root hash, hash offset,
# size, tool versions). The build is deterministic: the same BASE, patches and
# tool versions give the same root hash (docs/REPRODUCE.md).
set -euo pipefail
OUT=${1:?out dir}
HERE=$(cd "$(dirname "$0")" && pwd)
BASE=${BASE:-$(sed -n 's/^BASE=${BASE:-\(.*\)}$/\1/p' "$HERE/build-release.sh")}
# Fixed filesystem and verity UUIDs: the root hash depends on every byte.
FS_UUID=4f1c5c3e-7a51-4c4b-9d0e-56f7d2a0c001
VERITY_UUID=4f1c5c3e-7a51-4c4b-9d0e-56f7d2a0c002
PY=lib/python3.14/dist-packages
export DOCKER_HOST=${DOCKER_HOST:-unix:///run/user/$(id -u)/docker.sock} PATH=$HOME/bin:$PATH
command -v mkfs.erofs veritysetup >/dev/null

D=$OUT/usr-local
[ -d "$D" ] && chmod -R u+w "$D"
rm -rf "$D" "$OUT/software.img" "$OUT/SOFTWARE"; mkdir -p "$D"
docker pull -q "$BASE" >/dev/null
echo "== copy /usr/local out of the vLLM image"
c=$(docker create "$BASE" true); trap 'docker rm "$c" >/dev/null 2>&1 || true' EXIT
docker export "$c" | tar -x -p -C "$D" --strip-components=2 usr/local
docker rm "$c" >/dev/null; trap - EXIT

echo "== apply the patches"
STAMP=$OUT/.stamp; touch "$STAMP"; sleep 1.1
patch -p0 -d "$D/$PY" --no-backup-if-mismatch -s < "$HERE/vllm-cc-fixes.patch"
patch -p0 -d "$D/$PY" --no-backup-if-mismatch -s < "$HERE/vllm-hisparse-cc.patch"
install -m 644 "$HERE/hisparse/cc_backend.py" "$HERE/hisparse/cc_graph.py" "$D/$PY/vllm/v1/hisparse/"
# The prompt-step kernels and the vLLM plugins that route to them (image/kernels, image/plugins). Each plugin is a
# package with a minimal .dist-info, so vLLM finds it through its `vllm.general_plugins` entry point; it does
# nothing unless serve.sh sets its variable. The kernels and the tuned MoE tile table go outside the Python packages.
for p in "$HERE"/plugins/*/; do
  n=$(basename "$p"); install -d -m 755 "$D/$PY/$n"; install -m 644 "$p"* "$D/$PY/$n/"
done
install -d -m 755 "$D/lib/vpc-kernels/moe-configs"
install -m 644 "$HERE"/kernels/*.py "$D/lib/vpc-kernels/"
install -m 644 "$HERE"/kernels/moe-configs/*.json "$D/lib/vpc-kernels/moe-configs/"
# The vLLM image's bytecode of a patched file no longer matches it. Remove it:
# the replica runs with PYTHONDONTWRITEBYTECODE=1 and compiles those few files
# in memory at start.
find "$D/$PY" -newer "$STAMP" -type f -name '*.py' | while read -r f; do
  n=$(basename "$f" .py); rm -f "$(dirname "$f")/__pycache__/$n".cpython-314*.pyc
done
# Everything the patch step touched gets the same fixed time (files and the
# directories they sit in); the rest keeps the vLLM image's times, which its
# bytecode headers check.
find "$D" -newer "$STAMP" -exec touch -h -d @0 {} +
touch -h -d @0 "$D"
find "$D" -newer "$STAMP" | grep . && { echo "unexpected new times"; exit 1; } || true
echo "changed files:"
find "$D" ! -type d ! -newermt @1 -printf '  %P\n'

echo "== EROFS image"
# Uncompressed, owner root (the vLLM image's /usr/local is root's), no xattrs,
# per-file times kept, fixed UUID and build time.
mkfs.erofs -T0 --preserve-mtime --all-root -x-1 -b4096 -U"$FS_UUID" "$OUT/software.img" "$D"
SIZE=$(stat -c %s "$OUT/software.img")
[ $((SIZE % 4096)) -eq 0 ] || { echo "size not 4K-aligned"; exit 1; }
echo "== dm-verity hash tree after the data"
RH=$(veritysetup format "$OUT/software.img" "$OUT/software.img" --hash-offset="$SIZE" \
       --data-blocks=$((SIZE / 4096)) --data-block-size=4096 --hash-block-size=4096 \
       --hash=sha256 --format=1 --salt=- --uuid="$VERITY_UUID" | awk '/^Root hash:/{print $3}')
[ ${#RH} -eq 64 ] || { echo "no root hash"; exit 1; }
cat > "$OUT/SOFTWARE" <<EOT
BASE=$BASE
ROOTHASH=$RH
HASHOFFSET=$SIZE
SIZE=$(stat -c %s "$OUT/software.img")
MKFS_EROFS=$(mkfs.erofs --version 2>&1 | head -1)
VERITYSETUP=$(veritysetup --version)
EOT
cat "$OUT/SOFTWARE"
