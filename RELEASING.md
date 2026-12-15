# Releasing

How a release of VGAIN Private Compute goes from a commit to a signed
manifest that customers check. [docs/VERIFY.md](docs/VERIFY.md) and
[docs/REPRODUCE.md](docs/REPRODUCE.md) are the customer's side of the same
steps.

There are three kinds of release, each built from the same commit:

| Kind | Name | Image |
|---|---|---|
| Replica (GPU enclave) | `vpc-<date>-<n>` | `ghcr.io/vgallant-ai/vpc-replica` |
| Certificate broker | `vpcb-<date>-<n>` | `ghcr.io/vgallant-ai/vpc-broker` |
| Trustee front | `vpct-<date>-<n>` | `ghcr.io/vgallant-ai/vpc-trustee` |

## 1. Commit and Test

Every release starts from a commit on `main`. The build scripts refuse a tree
with uncommitted changes to `cmd/`, `internal/`, `image/` or `go.mod`, because
the commit goes into the image (`/opt/vpc/SOURCE_COMMIT`) and the Go programs
must rebuild byte for byte from it.

```sh
gofmt -l . && go vet ./... && go test ./... && (cd tools && go test ./...)
```

## 2. Build

```sh
REG=ghcr.io/vgallant-ai/vpc-trustee image/build-trustee.sh vpct-<date>-<n>
REG=ghcr.io/vgallant-ai/vpc-broker  image/build-broker.sh  vpcb-<date>-<n>
REG=ghcr.io/vgallant-ai/vpc-replica image/build-release.sh vpc-<date>-<n>
```

Each script pushes the image and prints its digest. The replica build also
builds the software disk (`image/build-software.sh`) and prints its root hash
and hash offset, which go into `DISKS["sw"]` in `deploy/mkdeploy.py`; copy
its `SOFTWARE` file to `releases/<release>/`. It checks that every Python
package file on the disk equals the vLLM image's, except the files the two
patches change or add, and that the image's files equal the vLLM image's
except what the Dockerfile adds (`image/layer_check.py`).

## 3. Measure

`deploy/deploy.sh … --dry` writes the workload to `deploy/out/` and prints
the MRCONFIGID a quote of it will carry, without deploying anything:

```sh
deploy/deploy.sh --trustee <trustee image@sha256:…> vpct-<date>-<n> --dry
deploy/deploy.sh <replica image@sha256:…> vpc-<date>-<n> --dry
```

A broker certifies only the measurements it is given: `accept.json` lists
the replica releases it may certify and `trustee-accept.json` the Trustee
releases whose answers it accepts. MRTD and RTMR0–2 are fixed by Kata's
firmware, kernel and command line; MRCONFIGID comes from the dry runs. Then:

```sh
deploy/deploy.sh --broker <broker image@sha256:…> vpcb-<date>-<n> accept.json trustee-accept.json --prod --dry
```

A certificate for our names that no published release accounts for (one
issued by a broker release that was never recorded, say) is retired by
revoking it. List it in `revoke.json`, as `[{"sha256": <SHA-256 of the
certificate's DER>, "serial": <hex>}, …]`, and add `--revoke revoke.json` to
the broker dry run. The list is measured with the rest of the broker's
configuration, so the release itself shows which certificates its brokers
may revoke.

## 4. Deploy, in Order

1. **Trustee.** The brokers check every quote with it.
2. **Brokers.** Each creates fresh ACME accounts inside its enclave at start.
   Google, the CA the brokers ask first (Let's Encrypt is the backup), needs
   an unused EAB key per broker (`gcloud
   publicca external-account-keys create --format=json`, saved as `b0.json`
   and `b1.json` in the Secret `vpc-broker-eab`): a key binds one account
   only. Without a key, or with a used one, the broker serves with Let's
   Encrypt alone (`/healthz` shows one account and its `issue_order`).
3. **CAA.** `vpc-caa -brokers <broker>:8443,… -mrconfigid <broker MRCONFIGID>`
   checks each broker's attestation and prints the CAA record set naming only
   its accounts; `-apply` writes it. Until then the brokers' new accounts
   cannot get certificates.
4. **Revoke,** if the broker release lists certificates. Send them to one
   broker: `curl -k --data-binary @revoke.pem https://<broker>:8443/v1/revoke`.
   The broker refuses any certificate a replica is serving, proves control
   of the names with TLS-ALPN-01 without finalizing an order (so nothing is
   issued and no certificate allowance is used), revokes each certificate
   with reason cessationOfOperation, and deactivates the authorizations.
   `/healthz` shows each certificate's result under `revocations`. The CA
   checks CAA first, so this works only after step 3. `vpc-audit` then
   lists those certificates as REVOKED, and they no longer fail it.
5. **Replicas,** one at a time, so the other keeps serving. Each gets its
   certificate from a broker only after the broker has checked its quote
   against `accept.json`.

Let's Encrypt allows 5 certificates for the same names per week, so a
replica that restarts again and again can run out.

## 5. Record and Sign

Commit `releases/<release>/` (see [releases/README.md](releases/README.md))
and `deploy/out/<release>-<kind>-prod/` for each release, and push to `main`.
A replica release that the new broker release accepts is recorded with it,
even before it is deployed; a broker release whose appraisal code differs
from the new one is removed (releases/README.md says why).
The `release-manifests` workflow builds a manifest for every recorded
release, publishes SLSA build provenance, and keyless-signs each manifest
with cosign on a GitHub-hosted runner (entry in the public Rekor log). Only
this workflow's identity on `refs/heads/main` passes the customer's check.

A second job of the same workflow publishes each new release's manifest
and `.sigstore.json` bundle as a GitHub Release named after the release,
tagged at the commit the manifest was built from. Release immutability is
on for this repository: a published release's files cannot be changed or
removed, its tag cannot move, and GitHub signs a release attestation
(`gh release verify <release>`). A release is published once, by the first
run that signs it; later runs leave it as it is. The publishing job has no
signing identity, and the signing job cannot write to the repository.

Copy each release's two files from its GitHub Release into the evidence
store, then run [`vgain-attest`](https://github.com/vgallant-ai/vgain-attest)
against the live endpoint. It must exit 0.

## 6. Afterwards

- Add the release to the results in [docs/REPRODUCE.md](docs/REPRODUCE.md)
  once its reproduction has been run.
- Retire the previous release from `accept.json` at the next broker release.
- Security fixes follow [SECURITY.md](SECURITY.md) and
  [docs/ADVISORIES.md](docs/ADVISORIES.md).
