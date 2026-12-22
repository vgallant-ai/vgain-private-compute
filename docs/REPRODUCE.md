# Reproduce a Release

Each VGAIN Private Compute enclave runs images pinned by digest. The agent policy pins those digests, initdata carries the policy, and the quote's MRCONFIGID is the SHA-384 of initdata. This file shows how to go from the source to the MRCONFIGID a quote carries, and how to check that the images at those digests hold what the source says. [VERIFY.md](VERIFY.md) checks a running endpoint against a release; this file checks the release against its source.

Results of each run: [Results](#results).

## The Chain

| Link | What You Check | Step |
|---|---|---|
| Source | The release names a commit. Each image carries it in `/opt/vpc/SOURCE_COMMIT`. | 1 |
| Go programs (`vpc-term`, `vpc-broker`, `vpc-trustee`) | They rebuild **byte for byte** from that commit. | 2 |
| The replica's base (from `vpc-2026.12.06-1`) | The image is **the vLLM project's published image**, pinned by digest, file for file, with `/usr/local` emptied and only what the Dockerfile adds. | 3 |
| The replica's software disk (from `vpc-2026.12.06-1`) | It **rebuilds to the same dm-verity root hash** the policy measures: the vLLM image's `/usr/local` with the reviewed patches and the files the release adds (Step 3 lists them). | 3 |
| The replica's base (`vpc-2026.12.05-1`) | The image's lower layers **are the vLLM project's published image**, pinned by digest, unchanged. The layers on top add only what the Dockerfile says. | 3 |
| The replica's Python packages | From `vpc-2026.12.06-1`: every file equals the vLLM image's own, except the files the patches change and the files the release adds. `vpc-2026.12.05-1`: every file equals the vLLM image's own, except the one file `image/vllm-cc-fixes.patch` changes, which equals the vLLM image's file plus the patch. Earlier releases: every file equals a file of a **published wheel**, except the three files the patch changed then. | 3 |
| Bytecode | Every `.pyc` holds the compiled code of the source beside it. | 3 |
| The rest of the replica image | OS packages added by the Dockerfile come from Ubuntu's signed archive and match their checksums. The profile and helpers equal the source. Earlier releases: the interpreter is a published CPython build, the base is a pinned Ubuntu image, and the CUDA home is the symlinks in `image/cudahome.links`. | 4 |
| Trustee's Attestation Service | It is CoCo's own published image for Trustee v0.23.0, pinned by digest. | 5 |
| Agent policy and initdata | They regenerate **byte for byte** from the image digests. | 6 |
| MRCONFIGID | It is the SHA-384 of `initdata.measured.toml`. It equals the release record, the signed manifest and the quote. | 6 |
| Model disks | They rebuild from the Hugging Face repository and commit the manifest names, with the Modelwrap release it names, to the same fingerprint. | [VERIFY.md Step 6](VERIFY.md#step-6-rebuild-the-model-disks-optional) |
| MRTD, RTMR0–2 | They come from Kata 4.4.0's TD firmware, guest kernel and kernel command line. | [Known Limits](#known-limits) |

## What a Release Publishes

- `releases/<release>/release.json`: the kind (replica, broker or trustee), its deploy directory, the source commit and the measurements a quote must carry.
- `deploy/out/<release>-<kind>-prod/`: the workload as applied, with images pinned by digest (`<kind>.yaml`), the policy inputs (`settings/`, `initdata.toml`) and the initdata the quote measures (`initdata.measured.toml`).
- The release manifest, signed by our GitHub Actions release workflow on a GitHub-hosted runner and logged in the public Rekor log. Get and check it as in [VERIFY.md Step 3](VERIFY.md#step-3-get-the-release-manifest-and-check-its-signature).
- For a replica up to `vpc-2026.12.04-4`, `releases/<release>/wheels.list`: the published wheel of every Python package, with its URL and SHA-256. From `vpc-2026.12.05-1` the replica is built on the vLLM project's image, which `image/build-release.sh` names by digest (`BASE`) at the release's source commit.
- For a replica from `vpc-2026.12.06-1`, `releases/<release>/SOFTWARE`: the software disk's base image, root hash, hash offset, size and the `mkfs.erofs` and `veritysetup` versions that built it.
- For a broker, `releases/<release>/accept.json` and `trustee-accept.json`: the replica and Trustee measurements it may certify. They are inputs of its policy.

## What You Need

- git, Python 3.12 or later with PyYAML, and Docker (or any tool that pulls an image by digest and copies files out of it).
- The Go that the release's `go.mod` names on its `go` line, such as Go 1.27.4. Releases whose `go.mod` says `go 1.26.0` were built with Go 1.26.5. With any Go 1.21 or later installed, `GOTOOLCHAIN=go1.27.4 go version` fetches that exact toolchain and checks it against Go's checksum database.
- Kata Containers 4.4.0 tools: `kata-tools-static-4.4.0-amd64.tar.zst` from Kata's 4.4.0 release, SHA-256 `bec610d4e01eb97eb41f1f00848e44fdf0d3422a881b2b751abe867a656ee40b`. Unpack it and point `KATA_TOOLS` at its `opt/kata`. It carries `genpolicy` and `rules.rego` (SHA-256 `0dd95a1d9d194e8e2ce71ba5befb40c813475457b100c35d9f26a1dc77894d10`).
- The release's images, which the deploy files name. They are public at `ghcr.io/vgallant-ai`.

## Step 1. Pick the Release and Its Source

```sh
git clone https://github.com/vgallant-ai/vgain-private-compute && cd vgain-private-compute
REL=<release>                                          # ls releases/
SRC=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_commit"])' releases/$REL/release.json)
git worktree add ../src $SRC
grep -h 'image:' deploy/out/$REL-*-prod/*.yaml | sort -u
```

Two checkouts serve two purposes. `../src` holds the release's source commit, which the image was built from. Its Go source, patch, profile and `build-release.sh` (which names the base image) are the build inputs; for releases up to `vpc-2026.12.04-4`, so is `cudahome.links`. The `vgain-private-compute` checkout holds the commit that recorded the release. Run the check tools (`image/*_check.py`, `image/fetch_wheels.py`) and `deploy/deploy.sh` from here, and the commands below assume this directory. A release is recorded after it is deployed, so `$SRC` is an earlier commit.

Take the image the release built, then copy files out of it without running it:

```sh
IMG=<the image@sha256:… from above>
docker pull "$IMG" && C=$(docker create "$IMG")
docker cp $C:/opt/vpc/SOURCE_COMMIT - | tar -xO       # equals $SRC
docker cp $C:/opt/vpc/RELEASE - | tar -xO             # equals $REL
```

## Step 2. Rebuild the Go Programs

Each image holds one program built from the source: `vpc-term` in a replica, `vpc-broker` in a broker, and `vpc-trustee` in the Trustee enclave.

```sh
P=vpc-term                                            # or vpc-broker, vpc-trustee
GO=go$(sed -n 's/^go //p' ../src/go.mod); [ $GO = go1.26.0 ] && GO=go1.26.5   # see What You Need
(cd ../src && GOTOOLCHAIN=$GO CGO_ENABLED=0 go build -trimpath -buildvcs=false -ldflags "-s -w -buildid=" -o /tmp/$P ./cmd/$P)
docker cp $C:/opt/vpc/bin/$P - | tar -xO > /tmp/$P.image
cmp /tmp/$P /tmp/$P.image && echo "byte for byte"
GOTOOLCHAIN=$GO go version -m /tmp/$P.image | head -3   # $GO, and the module versions
```

The build flags remove everything that depends on the machine, the path or the time: `-trimpath` drops paths, `-buildvcs=false` drops the git state, and `-buildid=` drops the build ID. The modules are fixed by `go.sum`.

## Step 3. Check the Replica's Python Packages

Releases from `vpc-2026.12.05-1` on are built on the vLLM project's own published image. From `vpc-2026.12.06-1` the software (CUDA, the Python packages, vLLM) is not in the image: it is on a separate read-only disk sealed with dm-verity, which the enclave mounts at `/usr/local` after checking its root hash against the measured policy, as it does the model disk. Follow the section for your release. Earlier replica releases ran a virtual environment installed from published wheels: for those, follow [Releases Up to vpc-2026.12.04-4](#releases-up-to-vpc-20261204-4).

### Releases From vpc-2026.12.06-1

`image/build-release.sh` names the vLLM image by digest (`BASE`). The release has two parts:

- **The image.** The vLLM image with `/usr/local` emptied, two Ubuntu packages and `/opt/vpc` added, flattened into one layer with the vLLM image's configuration (plus `PYTHONDONTWRITEBYTECODE=1` and our entrypoint).
- **The software disk.** From `vpc-2026.12.21-1` (Muse Glimmer 1.5): the vLLM image's `/usr/local`, unpatched, plus the two attention kernels in `image/kernels/` (installed at `/usr/local/lib/vpc-kernels`) and two vLLM plugins in `image/plugins/`: `mg_kern` routes to the kernels, and `mg_schema` makes a requested JSON schema apply to the model's answer (vLLM issues 52594 and 75779). Releases `vpc-2026.12.06-1` to `vpc-2026.12.19-1` (Qwen) applied the reviewed patch `image/vllm-hisparse-cc.patch` with the two files it used, and from `vpc-2026.12.13-2` four plugins and their kernels; those files are in the repository's history at those releases' commits. Releases `vpc-2026.12.06-1` and `vpc-2026.12.07-1` applied a second patch, `image/vllm-cc-fixes.patch`, which vLLM has since fixed upstream. `image/build-software.sh` builds it as an uncompressed EROFS image with a dm-verity hash tree after the data. The policy measures its root hash and hash offset (`VPC_SW_ROOTHASH`, `VPC_SW_HASHOFFSET`), and the signed manifest names them under `software_disk`.

**The image, file by file.** Export both images and compare every file by type, mode, owner, size, content and link target:

```sh
BASE=$(sed -n 's/^BASE=${BASE:-\(.*\)}$/\1/p' ../src/image/build-release.sh)
docker pull "$BASE"
docker image inspect "$IMG" --format '{{len .RootFS.Layers}}'      # 1
docker export "$(docker create "$BASE" true)" > /tmp/base.tar
docker export "$(docker create "$IMG" true)" > /tmp/image.tar
python3 -I ../src/image/layer_check.py /tmp/base.tar /tmp/image.tar
```

It lists every difference outside `/usr/local` and marks the ones it does not expect. The expected ones are `/opt/vpc`, the files of the Ubuntu packages the Dockerfile adds or upgrades (from dpkg's own file lists), dpkg's records of them, and the empty files Docker creates in every container. Its last line ends with `unexpected 0`.

**The configuration.** The image runs with the vLLM image's environment plus one variable:

```sh
env() { docker image inspect "$1" --format '{{range .Config.Env}}{{println .}}{{end}}' | sort; }
diff <(env "$BASE") <(env "$IMG")                     # > PYTHONDONTWRITEBYTECODE=1
docker image inspect "$IMG" --format '{{json .Config.Entrypoint}}'   # ["/opt/vpc/entrypoint.sh"]
```

**The software disk.** Rebuild it from the source at the release's commit. You need Docker, `mkfs.erofs` and `veritysetup`; the versions used are in `releases/$REL/SOFTWARE`, and the root hash depends on the `mkfs.erofs` version:

```sh
(cd ../src && image/build-software.sh /tmp/sw)                # about 24 GB of disk
grep -E 'ROOTHASH|HASHOFFSET' /tmp/sw/SOFTWARE
grep -A1 -E 'VPC_SW_(ROOTHASH|HASHOFFSET)' deploy/out/$REL-slots-prod/slots.yaml
```

The root hash and hash offset equal the ones the policy measures (and the manifest's `software_disk`). The root hash covers every byte of the disk, so the disk the enclave mounts is the one you built.

**The disk's Python packages** equal the vLLM image's, file for file, except the added (and, up to `vpc-2026.12.19-1`, patched) files. `record_check.py` checks every file against the hashes in its package's `RECORD`. Run it in the vLLM image and in ours with the rebuilt disk mounted:

```sh
SP=/usr/local/lib/python3.14/dist-packages
chk() { docker run --rm --network none --entrypoint python3 -v "$PWD/image/record_check.py:/x/record_check.py:ro" "$@" -I /x/record_check.py $SP | sort; }
diff <(chk "$BASE") <(chk -v /tmp/sw/usr-local:/usr/local:ro "$IMG")
```

It prints a `MOD` line for each file the patch changes, an `EXTRA` line for each file the release adds, and a `NORECORD` line for each plugin's package metadata (the plugins are source in this repository, not wheels, so they have no `RECORD`). From `vpc-2026.12.21-1` there is no patch, so no `MOD` line:

```
> EXTRA mg_kern/__init__.py
> EXTRA mg_schema/__init__.py
> NORECORD mg_kern-0.1.0.dist-info
> NORECORD mg_schema-0.1.0.dist-info
```

From `vpc-2026.12.13-2` to `vpc-2026.12.19-1`:

```
> EXTRA gdn_conv/__init__.py
> EXTRA hc_candidate/__init__.py
> EXTRA moe_candidate/__init__.py
> EXTRA qsa_candidate/__init__.py
> EXTRA vllm/v1/hisparse/cc_backend.py
> EXTRA vllm/v1/hisparse/cc_graph.py
> MOD vllm-0.35.0rc1.dev892+g5a571ad7f.dist-info vllm/platforms/cuda.py
> MOD vllm-0.35.0rc1.dev892+g5a571ad7f.dist-info vllm/v1/core/block_pool.py
> MOD vllm-0.35.0rc1.dev892+g5a571ad7f.dist-info vllm/v1/hisparse/runtime.py
> MOD vllm-0.35.0rc1.dev892+g5a571ad7f.dist-info vllm/v1/worker/gpu/cudagraph_utils.py
> NORECORD gdn_conv-0.1.0.dist-info
> NORECORD hc_candidate-0.1.0.dist-info
> NORECORD moe_candidate-0.1.0.dist-info
> NORECORD qsa_candidate-0.1.0.dist-info
```

For `vpc-2026.12.06-1` and `vpc-2026.12.07-1` it prints the two `cc_*` `EXTRA` lines and five `MOD` lines under `vllm-0.1.dev26393+gf247de72b.dist-info`: the four above plus `vllm/v1/conf_compute_utils.py`.

Both runs also print the same 621 `MISSING` lines for `nixl_cu13-1.5.2.dist-info` from the nightly image on: C++ headers its `RECORD` lists under `/usr/include/python3.14/nixl-cu13` that the vLLM image itself does not contain. They are the same on both sides, so `diff` shows none of them.

The kernels in `/usr/local/lib/vpc-kernels` sit outside any Python package. The root hash covers them; compare them with `image/kernels/` directly:

```sh
diff -r ../src/image/kernels /tmp/sw/usr-local/lib/vpc-kernels && echo same
```

`build-software.sh` copies the vLLM image's `/usr/local` and adds the repository's own files from `image/` (up to `vpc-2026.12.19-1` it also applied the patch), so the matching root hash already shows they are the vLLM files plus the repository's own files. The added files have no bytecode on the disk; the replica compiles them in memory at start.

**Bytecode.** Compile each source again with the image's own interpreter and compare with its `.pyc`:

```sh
docker run --rm --network none --entrypoint python3 -v /tmp/sw/usr-local:/usr/local:ro \
  -v "$PWD/image/pyc_check.py:/x/pyc_check.py:ro" "$IMG" -I /x/pyc_check.py $SP /usr/lib/python3.14   # "… 0 problems"
```

### Release vpc-2026.12.05-1

`image/build-release.sh` names the vLLM image by digest (`BASE`). The Dockerfile adds four layers on top of it: two Ubuntu packages, `/opt/vpc`, the one patched vLLM file, and that file's bytecode. One local change sits on top of vLLM: `image/vllm-cc-fixes.patch`, which you can read in the repository.

The image's lower layers are the vLLM image's layers, unchanged. Docker identifies each layer by the SHA-256 of its content:

```sh
BASE=$(sed -n 's/^BASE=${BASE:-\(.*\)}$/\1/p' ../src/image/build-release.sh)
docker pull "$BASE"
L() { docker image inspect "$1" --format '{{range .RootFS.Layers}}{{println .}}{{end}}' | grep .; }
N=$(L "$BASE" | wc -l)
diff <(L "$BASE") <(L "$IMG" | head -n $N) && echo "same $N base layers"
L "$IMG" | tail -n +$((N + 1))                        # the four added layers
docker history --no-trunc "$IMG" | head -8             # the Dockerfile steps that made them
```

To see every file the four added layers hold, read them from the registry without Docker:

```sh
R=vgallant-ai/vpc-replica
T=$(curl -s "https://ghcr.io/token?scope=repository:$R:pull" | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])')
curl -s -H "Authorization: Bearer $T" -H 'Accept: application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json' \
  https://ghcr.io/v2/$R/manifests/${IMG#*@} \
  | python3 -c 'import json,sys; print(*[l["digest"] for l in json.load(sys.stdin)["layers"][int(sys.argv[1]):]], sep="\n")' $N \
  | while read -r b; do echo "== $b"; curl -sL -H "Authorization: Bearer $T" https://ghcr.io/v2/$R/blobs/$b | tar -tzv; done
```

The Python packages equal the vLLM image's, file for file, except the patched one. `record_check.py` checks every file against the hashes in its package's `RECORD`. Run it in both images and compare:

```sh
SP=/usr/local/lib/python3.14/dist-packages
chk() { docker run --rm --network none --entrypoint python3 -v "$PWD/image/record_check.py:/x/record_check.py:ro" "$1" -I /x/record_check.py $SP | sort; }
diff <(chk "$BASE") <(chk "$IMG")
```

The only line it prints is the patched file:

```
> MOD vllm-0.1.dev26393+gf247de72b.dist-info vllm/v1/conf_compute_utils.py
```

That file is the vLLM image's file with the patch applied:

```sh
F=vllm/v1/conf_compute_utils.py
B=$(docker create "$BASE"); docker cp $B:$SP/$F - | tar -xO > /tmp/ccu.py; docker rm $B
patch /tmp/ccu.py < ../src/image/vllm-cc-fixes.patch
docker cp $C:$SP/$F - | tar -xO | cmp - /tmp/ccu.py && echo "vLLM's file plus the patch"
```

Python runs bytecode from `__pycache__` instead of the source when the bytecode's header says it is current. The header does not prove which code is inside, so compile each source again with the image's own interpreter and compare:

```sh
docker run --rm --network none --entrypoint python3 -v "$PWD/image/pyc_check.py:/x/pyc_check.py:ro" "$IMG" \
  -I /x/pyc_check.py $SP /usr/lib/python3.14          # "… bytecode files checked, 0 problems"
```

### Releases Up to vpc-2026.12.04-4

The replica runs vLLM in a Python virtual environment. Every package in it was installed from a published wheel. One local change sits on top: `image/vllm-cc-fixes.patch`, which you can read in the repository.

Copy the packages and the interpreter out of the image. Then fetch, for each package, the published wheel its `WHEEL` file names, and compare every file:

```sh
SP=/home/ubuntu/qwen38-bench/venv/lib/python3.12/site-packages
PY=/home/ubuntu/.local/share/uv/python/cpython-3.12.14-linux-x86_64-gnu
docker cp $C:$SP - | tar -x -C /tmp                   # → /tmp/site-packages
docker cp $C:$PY - | tar -x -C /tmp                   # → /tmp/cpython-3.12.14-linux-x86_64-gnu
python3 -I image/fetch_wheels.py /tmp/site-packages /tmp/wheels \
  --extra-index https://download.pytorch.org/whl/cu132/ \
  --index vllm=https://wheels.vllm.ai/95be27ae635bd56b1a954ecc6697d2eee6eb2161/vllm/ > /tmp/wheels.list
diff <(grep -v '^#' releases/$REL/wheels.list) /tmp/wheels.list && echo "same wheels"
python3 -I image/wheel_check.py check /tmp/site-packages /tmp/wheels
```

The venv was installed with the PyTorch index ahead of PyPI, so some packages come from there. One of them, triton 3.8.0, is a different file from PyPI's under the same name. `fetch_wheels.py` checks each download against the digest its index publishes. When two indexes publish different files, it keeps the one whose own file list agrees with the installed one. vLLM's per-commit index publishes no digest, so `wheels.list` records the digest of the file we downloaded. `wheel_check.py` must print exactly these three lines:

```
MOD vllm vllm/v1/conf_compute_utils.py
MOD vllm vllm/v1/kv_offload/cpu/gpu_worker.py
MOD vllm vllm/v1/kv_offload/cpu/spec.py
```

Those three are the wheel's files with the patch applied:

```sh
S=$(cd ../src && pwd)
F="vllm/v1/conf_compute_utils.py vllm/v1/kv_offload/cpu/gpu_worker.py vllm/v1/kv_offload/cpu/spec.py"
mkdir /tmp/p
python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall("/tmp/p", sys.argv[2:])' /tmp/wheels/vllm-*.whl $F
(cd /tmp/p/vllm && patch -p0 < $S/image/vllm-cc-fixes.patch)
for f in $F; do cmp /tmp/p/$f /tmp/site-packages/$f && echo "same $f"; done
```

Python runs bytecode from `__pycache__` instead of the source when the bytecode's header says it is current. The header does not prove which code is inside, so compile each source again with the image's own interpreter and compare:

```sh
/tmp/cpython-3.12.14-linux-x86_64-gnu/bin/python3.12 -I image/pyc_check.py \
  /tmp/site-packages /tmp/cpython-3.12.14-linux-x86_64-gnu/lib/python3.12   # "… bytecode files checked, 0 problems"
```

## Step 4. Check the Rest of the Replica Image

### Releases From vpc-2026.12.05-1

The interpreter, CUDA and everything else below `/opt/vpc` come from the vLLM image's layers, which Step 3 showed are unchanged. From `vpc-2026.12.06-1`, Step 3's `layer_check.py` shows the same file by file (and CUDA is on the software disk); the checks below apply to both.

**OS packages.** The Dockerfile installs `cryptsetup-bin` and `dmsetup` from Ubuntu's main archive, checked against Ubuntu's archive key, and records every installed version in `/opt/vpc/PACKAGES`:

```sh
docker cp $C:/opt/vpc/PACKAGES - | tar -xO | grep -E '^(cryptsetup-bin|dmsetup|libpopt0)='
docker run --rm --network none -v /tmp/sw/usr-local:/usr/local:ro --entrypoint dpkg "$IMG" --verify \
  | grep -vE '^missing +(/usr/share/(man|doc|locale)/|/var/(cache|lib|log)/apt)'   # prints nothing
```

`dpkg --verify` prints a line with `5` in its third column for any file whose content differs from the package's checksum, and there is none. From `vpc-2026.12.06-1`, run it with the software disk you rebuilt in Step 3 mounted at `/usr/local`, as the enclave runs: CUDA's packages install under `/usr/local/cuda-13.2`, which is on the disk, so without it `dpkg` lists those files as `missing`. For `vpc-2026.12.05-1`, leave out the `-v` mount: that image carries CUDA in its own layers.

**Serving profile and helpers.** As in the earlier releases below: `/opt/vpc/profile`, `/opt/vpc/entrypoint.sh` and `/opt/vpc/gpu_evidence.py` are copies of the source's `image/profile/`, `image/entrypoint.sh` and `image/gpu_evidence.py`. The image has no `/opt/vpc/cudahome` and no `/opt/vpc/cache`.

### Releases Up to vpc-2026.12.04-4

**Interpreter.** It is python-build-standalone release `20260814`, CPython 3.12.14, `install_only_stripped`, as uv installs it. Compare the copy from Step 3 with the published archive:

```sh
PBS=https://github.com/astral-sh/python-build-standalone/releases/download/20260814
T=cpython-3.12.14+20260814-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
curl -sSfL -o /tmp/$T "$PBS/$T"
curl -sSfL "$PBS/SHA256SUMS" | grep " $T\$" | (cd /tmp && sha256sum -c)
python3 -I image/tar_check.py /tmp/$T python /tmp/cpython-3.12.14-linux-x86_64-gnu
```

Expect these six differences, all made at install time:

- `lib/python3.12/_sysconfigdata__linux_x86_64-linux-gnu.py`: uv rewrites the build paths to the install path and the compiler names (`clang` → `cc`).
- `BUILD` and `lib/python3.12/EXTERNALLY-MANAGED`: uv adds them.
- `lib/python3.12/encodings/__pycache__/{__init__,aliases,utf_8}.cpython-312.pyc`: Python rewrote them on its first start. `pyc_check.py` checked them in Step 3.

**Base and OS packages.** The base is `ubuntu:noble-20260917@sha256:534baea6a22c03a63003dbc8dbe78fe34bc0d7e595d9a9dc9834884ff530eb55` (`image/build-release.sh`), so the image's first layer is Ubuntu's own. The Dockerfile then installs `cryptsetup-bin dmsetup gcc g++ libc6-dev ca-certificates` from Ubuntu's signed archive, and records every installed version in `/opt/vpc/PACKAGES`:

```sh
docker image inspect ubuntu@sha256:534baea6a22c03a63003dbc8dbe78fe34bc0d7e595d9a9dc9834884ff530eb55 --format '{{index .RootFS.Layers 0}}'
docker image inspect "$IMG" --format '{{index .RootFS.Layers 0}}'      # the same layer
docker cp $C:/opt/vpc/PACKAGES - | tar -xO
docker run --rm --network none --entrypoint dpkg "$IMG" --verify \
  | grep -vE '^missing +(/usr/share/(man|doc|locale)/|/var/(cache|lib|log)/apt)'   # prints nothing
```

`dpkg --verify` prints a line with `5` in its third column for any file whose content differs from the package's checksum, and there is none. The only lines it prints are `missing` ones, which the filter drops. Those are files the Ubuntu base image never installs (its `/etc/dpkg/dpkg.cfg.d/excludes` drops man pages, documentation and translations) and the apt cache directories the Dockerfile empties.

**CUDA home.** `/opt/vpc/cudahome` holds only symlinks into the venv's NVIDIA wheels, and `image/cudahome.links` lists them:

```sh
docker cp $C:/opt/vpc/cudahome - | tar -tv | awk '$1 ~ /^l/ {print $6, $8}' | sed 's|^cudahome/||' | sort | diff - <(sort $S/image/cudahome.links)
```

**Serving profile and helpers.** `/opt/vpc/profile`, `/opt/vpc/entrypoint.sh` and `/opt/vpc/gpu_evidence.py` are copies of the source's `image/profile/`, `image/entrypoint.sh` and `image/gpu_evidence.py`:

```sh
docker cp $C:/opt/vpc/profile - | tar -x -C /tmp && diff -r /tmp/profile $S/image/profile
for f in entrypoint.sh gpu_evidence.py; do docker cp $C:/opt/vpc/$f - | tar -xO | cmp - $S/image/$f; done
```

## Step 5. Check Trustee's Attestation Service

The Trustee enclave runs two containers: our `vpc-trustee` front (Step 2) and CoCo's gRPC Attestation Service, `ghcr.io/confidential-containers/staged-images/coco-as-grpc@sha256:3a656ce005fffbe702ab2d857845f46bacda4fa0024d3911dad93b66db864900`. CoCo publishes that image under the commit of Trustee's `v0.23.0` tag. It is a lightweight tag, so `git ls-remote` shows the commit itself:

```sh
git ls-remote https://github.com/confidential-containers/trustee refs/tags/v0.23.0     # 564a3ba51eaedd4734e88e1883a905dd780ee45b
docker buildx imagetools inspect ghcr.io/confidential-containers/staged-images/coco-as-grpc:564a3ba51eaedd4734e88e1883a905dd780ee45b | grep Digest
# or, without buildx: the SHA-256 of the manifest is the digest
skopeo inspect --raw docker://ghcr.io/confidential-containers/staged-images/coco-as-grpc:564a3ba51eaedd4734e88e1883a905dd780ee45b | sha256sum
```

## Step 6. Regenerate the Policy, the Initdata and MRCONFIGID

`deploy/deploy.sh --dry` builds the workload from an image digest and stops before applying it. Kata's `genpolicy` reads each image's layers from the registry to write the agent policy. Run it in the `vgain-private-compute` checkout, whose commit recorded the release and its deploy files:

```sh
export KATA_TOOLS=<unpacked Kata tools>/opt/kata
deploy/deploy.sh "$IMG" $REL --dry                                          # replica
deploy/deploy.sh --trustee "$IMG" $REL --dry                                # Trustee
deploy/deploy.sh --broker "$IMG" $REL releases/$REL/accept.json releases/$REL/trustee-accept.json --prod --dry
git diff --stat -- deploy/out/                         # no difference from the committed deploy files
sha384sum deploy/out/$REL-*-prod/initdata.measured.toml
```

The SHA-384 equals `td.mr_config_id` in `releases/$REL/release.json`, the signed manifest's MRCONFIGID, and the MRCONFIGID in the quote ([VERIFY.md Step 4](VERIFY.md#step-4-check-the-tdx-quote-with-googles-go-tdx-guest)). `initdata.measured.toml` holds the whole agent policy as text: no exec into the containers, no log streaming, and each container's image by digest and its layers.

`deploy/out/layers-cache.json` only saves genpolicy from reading layers again; it records each layer's users and groups. Replace its content with `[]` (an empty list) and the output is the same.

## Known Limits

- **Image digests are not byte-reproducible.** Docker's builder records file times and a creation time, so a rebuilt image gets another digest. That is why Steps 2–5 check the content of the image *at the digest the policy pins*, rather than rebuilding the digest.
- **The software disk rebuilds only with the same tools.** The root hash depends on every byte, and `mkfs.erofs` lays files out differently across versions. Use the `mkfs.erofs` and `veritysetup` versions the release names. Two builds of `vpc-2026.12.06-1` on different file systems (ext4 and tmpfs) gave the same root hash.
- **The vLLM image's own FlashInfer timing kernel** needs `cusparse.h`, which that image does not ship. It is an optional kernel that only records times; vLLM skips it, and the software disk, like the vLLM image, does not have it.
- **The vLLM project's image is taken as published.** From `vpc-2026.12.05-1`, Step 3 shows that the replica adds nothing to that image beyond what the Dockerfile says. It does not rebuild the vLLM image itself. vLLM's own build installs a few compiled FlashInfer kernels that no package file list names; `record_check.py` reports them as `EXTRA` in the vLLM image and in ours alike.
- **The replica's compiled-kernel cache** (`/opt/vpc/cache`, about 344 MB, releases up to `vpc-2026.12.04-4`; later ones carry none) is copied from a run of the same release in the debug twin, so the replica does not compile GPU kernels at every start. Those kernels are compiled for this GPU and are not rebuilt from source here. They run inside the measured image like the rest of it.
- **MRTD and RTMR0–2 are read from quotes, not recomputed.** They are fixed by Kata 4.4.0's TD firmware, guest kernel and kernel command line, and by the TD's memory size and vCPU count, so they change when a release changes those (`vpc-2026.12.06-1`: 184 GiB, 64 vCPUs). Recomputing them from Kata's published artifacts is not part of this procedure yet.
- **OS packages are checked with `dpkg --verify`**, which compares each file with the checksums the package lists. It does not compare the files with the `.deb`s in Ubuntu's archive.
- **The venv's own files** (releases up to `vpc-2026.12.04-4`: `pyvenv.cfg`, the `bin/` scripts uv wrote) are not compared with anything. They are short text files to read.

## Results

The whole procedure was first run on 3 Dec 2026, on releases built before this repository was published. Those releases came from the code's private history, so their source commits are not here and they are not listed. Results for each public release are added to this section, starting with the first one.

### 7 Dec 2026: Replica vpc-2026.12.06-1 and Broker vpcb-2026.12.06-1

Run on 7 Dec 2026 from a fresh clone (commit `788cb60ed22c`), with Go 1.27.4 and the Kata 4.4.0 tools named above, on the two releases serving at the time.

| Release | Source | Step 2 program (SHA-256 of the rebuild) | MRCONFIGID (Step 6) |
|---|---|---|---|
| Replica `vpc-2026.12.06-1` | `49d2b6a667af` | `vpc-term` `c3621848e8308654…`, byte for byte | `2bdcd9ec7b744889…` |
| Broker `vpcb-2026.12.06-1` | `cce0d1a603ed` | `vpc-broker` `2e5fb56726b27e77…`, byte for byte | `998cae23e92353f1…` |

- **Step 1.** The image's `SOURCE_COMMIT` and `RELEASE` equal the release record.
- **Step 3 (replica).** `layer_check.py` found 21,465 files equal to the vLLM image's (on 29 only the times differ), the vLLM image's 180,575 files under `/usr/local` absent (they are on the software disk), and 0 unexpected. The only change to the environment is `PYTHONDONTWRITEBYTECODE=1`. The software disk rebuilt to root hash `0cd5ebd65cf3…` and hash offset 23,710,687,232, the ones the policy measures. `record_check.py` printed exactly the two `EXTRA` and five `MOD` lines listed above. `pyc_check.py`: 35,502 bytecode files checked, 0 problems.
- **Step 4 (replica).** The package versions are as listed. With the rebuilt software disk mounted, `dpkg --verify` printed nothing. Without it, it listed the 2,393 files of CUDA's packages under `/usr/local/cuda-13.2` as `missing`: this run found that, and the Step 4 command above now mounts the disk. `entrypoint.sh`, `gpu_evidence.py` and the serving profile equal the source; there is no `/opt/vpc/cudahome` and no `/opt/vpc/cache`.
- **Step 6.** Both dry runs left `deploy/out/` unchanged, and each `initdata.measured.toml` hashes to the MRCONFIGID in its release record.
- **Also checked: replica `vpc-2026.12.07-1`** (source `ed23746e2e67`), which changes only `vpc-term` (the enclave now sets its clock from the NTS servers). Its `vpc-term` rebuilds byte for byte (`a9b5d5a37509dc4a…`), its software disk has the same root hash and offset, and its dry run's `initdata.measured.toml` hashes to its MRCONFIGID `1e271d98fcd886cf…`.

### 4 Dec 2026: the Three Releases Then Live

Run on 4 Dec 2026 from a fresh clone, with Go 1.27.4 and the Kata 4.4.0 tools named above, on the three releases serving at the time.

| Release | Source | Step 2 program (SHA-256 of the rebuild) | MRCONFIGID (Step 6) |
|---|---|---|---|
| Replica `vpc-2026.12.04-1` | `d02a69df2628` | `vpc-term` `beb88e6a527c9ad4…`, byte for byte | `bf62b82aeee331e0…` |
| Broker `vpcb-2026.12.04-1` | `d02a69df2628` | `vpc-broker` `01a100b1e48582c7…`, byte for byte | `27fff3d5c0fbccc3…` |
| Trustee `vpct-2026.12.03-4` | `3b66d339ea23` | `vpc-trustee` `34f760232f0b099e…`, byte for byte | `1687d2ae7d4686cf…` |

- **Step 1.** Each image's `SOURCE_COMMIT` and `RELEASE` equal the release record.
- **Step 3 (replica).** `fetch_wheels.py` fetched 199 wheels (4.2 GB), and the list equals `releases/vpc-2026.12.04-1/wheels.list`. `wheel_check.py` printed exactly the three `MOD` lines, and each of the three files equals the wheel's file with `vllm-cc-fixes.patch` applied. `pyc_check.py`: 29,135 bytecode files checked, 0 problems.
- **Step 4 (replica).** The interpreter archive passed `SHA256SUMS` and showed exactly the six differences listed. The image's first layer is the Ubuntu base layer. `dpkg --verify` printed nothing after the filter. The 46 CUDA home links, the serving profile, `entrypoint.sh` and `gpu_evidence.py` equal the source.
- **Step 5.** Trustee's `v0.23.0` tag is commit `564a3ba51eae…`, and CoCo's image under that commit has the pinned digest `3a656ce005ff…`. This run found that the tag is a lightweight one, which the `^{}` form in an earlier version of this page did not show; the commands above are corrected.
- **Step 6.** The three dry runs left `deploy/out/` unchanged, and each `initdata.measured.toml` hashes to the MRCONFIGID in its release record, which is the MRCONFIGID in the live quotes.
