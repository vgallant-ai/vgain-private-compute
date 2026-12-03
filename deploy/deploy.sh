#!/bin/bash
# Generate a measured enclave workload and (unless --dry) apply it.
#   deploy.sh <image@sha256:…> <release> [--twin] [--dry]
#       the GPU replicas (StatefulSet vpc-slot; --twin: vpc-twin)
#   deploy.sh --broker <image@sha256:…> <release> <accept.json> <trustee-accept.json>
#             [--slots r00,r01] [--prod] [--revoke revoke.json] [--dry]
#       the two certificate brokers (StatefulSet vpc-broker, CPU-only enclaves);
#       accept.json = the replica measurements they may certify;
#       trustee-accept.json = the Trustee enclave measurements they accept;
#       --prod uses Let's Encrypt production instead of staging;
#       --revoke names certificates the brokers may revoke (POST /v1/revoke),
#       a JSON list of {"sha256", "serial"}; it is measured like the rest
#   deploy.sh --trustee <front image@sha256:…> <release> [--twin] [--dry]
#       Trustee in its own CPU-only enclave (StatefulSet vpc-trustee)
# --twin: one exec/log-allowed debug replica (vpc-twin, slot t00); its policy,
#         and so its MRCONFIGID, differ from the production replicas'.
# Production policy = Kata 4.4 genpolicy defaults: no exec, no log streaming,
# image layers pinned; initdata carries it, so MRCONFIGID measures it.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
KIND=slots
if [ "${1:-}" = --broker ]; then KIND=broker; shift; fi
if [ "${1:-}" = --trustee ]; then KIND=trustee; shift; fi
IMG=${1:?image@digest}; REL=${2:?release}; shift 2
if [ $KIND = broker ]; then
  ACCEPT=$(realpath "${1:?accept.json}"); TACCEPT=$(realpath "${2:?trustee-accept.json}"); shift 2
fi
MODE=prod; DRY=0; SLOTS=r00,r01; CA=; REVOKE=
while [ $# -gt 0 ]; do case $1 in
  --twin) MODE=twin;; --dry) DRY=1;; --prod) CA=--prod;; --slots) SLOTS=$2; shift;;
  --revoke) REVOKE=$(realpath "$2"); shift;;
  *) echo "unknown $1"; exit 2;; esac; shift; done
[[ $IMG == *@sha256:* ]] || { echo "image must be pinned by digest"; exit 2; }
K=${KATA_TOOLS:?set KATA_TOOLS to the unpacked Kata 4.4.0 tools opt/kata (docs/REPRODUCE.md)}; DEF=$K/share/defaults/kata-containers
O=$HERE/out/$REL-$KIND-$MODE; rm -rf "$O"; mkdir -p "$O/settings/genpolicy-settings.d"
cp "$DEF/genpolicy-settings.json" "$O/settings/"
# common.d: this cluster (containerd 2.3 sends OCI runtime-spec 1.3.0; its pause image)
cp "$HERE"/genpolicy/common.d/*.json "$O/settings/genpolicy-settings.d/"
if [ $MODE = twin ]; then cp "$HERE"/genpolicy/twin.d/*.json "$O/settings/genpolicy-settings.d/"; fi
cp "$HERE/initdata.toml" "$O/initdata.toml"
Y=$O/$KIND.yaml
if [ $KIND = broker ]; then
  python3 "$HERE/mkdeploy.py" broker "$Y" "$IMG" "$REL" "$ACCEPT" "$TACCEPT" --slots "$SLOTS" $CA ${REVOKE:+--revoke "$REVOKE"}
elif [ $KIND = trustee ]; then
  python3 "$HERE/mkdeploy.py" trustee "$Y" "$IMG" "$REL"
else
  PUB=$(cat "${KEYLIST_PUB:-$HERE/keylist-signer.pub}")   # public key that signs the key list
  python3 "$HERE/mkdeploy.py" slots "$Y" "$IMG" "$REL" "$PUB" $([ $MODE = twin ] && echo --twin)
fi
cp "$Y" "$O/$KIND.unsigned.yaml"
cd "$HERE/out"   # layers_cache/ is shared between runs
"$K/bin/genpolicy" -y "$Y" -p "$DEF/rules.rego" -j "$O/settings" -u \
  --layers-cache-file-path="$HERE/out/layers-cache.json" --initdata-path="$O/initdata.toml" 2>&1 | tail -5
python3 - "$Y" > "$O/initdata.info" <<'PY'
import base64, gzip, hashlib, sys, yaml
for d in yaml.safe_load_all(open(sys.argv[1])):
    if d and d.get("kind") == "StatefulSet":
        a = d["spec"]["template"]["metadata"]["annotations"]["io.katacontainers.config.hypervisor.cc_init_data"]
raw = gzip.decompress(base64.b64decode(a))
open(sys.argv[1].rsplit("/", 1)[0] + "/initdata.measured.toml", "wb").write(raw)
print("initdata sha384 (expected MRCONFIGID):", hashlib.sha384(raw).hexdigest())
PY
cat "$O/initdata.info"
[ $DRY = 1 ] && { echo "dry run: $Y"; exit 0; }
kubectl apply -f "$Y"
