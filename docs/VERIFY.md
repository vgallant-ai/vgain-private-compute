# Verify Without Our Tool

VGAIN Private Compute runs each model in an Intel TDX confidential virtual
machine with NVIDIA GPUs in confidential-computing mode. Before you send a
prompt, you can check with public tools and public services that:

1. the server holding your HTTPS connection's key is a genuine Intel TDX
   enclave, not in debug mode (checked with Google's `go-tdx-guest` against
   Intel's own certificates and revocation lists);
2. it runs a published release: its measurements are the ones our release CI
   job signed, and the signature is in Sigstore's public log;
3. its GPUs pass NVIDIA's Remote Attestation Service;
4. it can only read the model weights the release names, which you can
   rebuild yourself;
5. its certificate was issued through our attested certificate broker and is
   recorded in Sigstore's public log.

Our open-source `vgain-attest` does all of this in one command. This page
does it by hand, so that you need not trust our tool either. Steps 1 to 5
are the core check; Steps 6 and 7 go further.

## What You Need

* `curl` 7.88 or later (for `-w '%{certs}'`), `openssl`, `jq`, `xxd`,
  `sha256sum` (on macOS, `shasum -a 256` wherever this page says
  `sha256sum`).
* Go 1.26 or later, to install Google's quote checker.
* `cosign` 2.4 or later, to check the release manifest's signature, and
  `openssl`, to read one field of its certificate.
* For Step 6 only: Docker, and disk space for the model.

Run every step in one shell, in an empty directory:

```bash
API=https://api.private.vgallant.ai
STORE=https://transparency.vgallant.ai
CI_ID='https://github.com/vgallant-ai/vgain-private-compute/.github/workflows/release-manifests.yml@refs/heads/main'
CI_ISSUER=https://token.actions.githubusercontent.com
# base64url (no padding) to bytes
b64url() { tr '_-' '/+' | awk '{ while (length($0) % 4) $0 = $0 "="; print }' | base64 -d; }
# a Sigstore bundle's certificate must say it was made on a GitHub-hosted runner
hosted() { jq -r '.verificationMaterial.certificate.rawBytes' "$1" | base64 -d |
  openssl x509 -inform der -noout -text | grep -A1 '1\.3\.6\.1\.4\.1\.57264\.1\.11' | grep -q github-hosted &&
  echo "GitHub-hosted runner: OK" || { echo "NOT a GitHub-hosted runner"; return 1; }; }
```

`CI_ID` is the Sigstore identity of our release workflow: the workflow file
`release-manifests.yml` in our public repository, run from the protected
`main` branch by GitHub Actions. Only that workflow can sign a release
manifest. `vgain-attest version` prints the same value.

The workflow must also have run on one of GitHub's own runners, never a
self-hosted one: a self-hosted runner is a machine we control, so its
signature would prove no more than our own. Fulcio writes the runner type
into the signing certificate (extension 1.3.6.1.4.1.57264.1.11), and
`hosted` checks it.

## Step 1. Ask the Endpoint About Your Connection

```bash
NONCE=$(openssl rand -hex 32)
curl -fsS "$API/v1/attestation?nonce=$NONCE" -o answer.json -w '%{certs}' > chain.pem
jq '{format, nonce, spki_sha256, release}' answer.json
```

The nonce is 32 random bytes that only you know, so an answer made earlier,
or for someone else, cannot contain it. `-w '%{certs}'` saves the
certificates of this very connection. The endpoint has several replicas,
each with its own key, and the answer must be checked against the replica
you reached. The endpoint answers without an API key; with one, add
`-H "Authorization: Bearer $VGAIN_API_KEY"` for a higher rate limit.

The answer's `release` names the release and replica slot the endpoint
claims to run. Steps 3 and 4 check that claim.

## Step 2. Check the Evidence Is About This Connection

The evidence is bound to your connection's key and your nonce by one hash:

```
digest     = SHA-256("attest-v1" || 0x00 || SHA-256(certificate's SubjectPublicKeyInfo, DER) || nonce)
REPORTDATA = the 64 lowercase hex characters of digest
GPU nonce  = the same 64 hex characters
```

```bash
SPKI=$(openssl x509 -in chain.pem -pubkey -noout | openssl pkey -pubin -outform DER | sha256sum | cut -d' ' -f1)
DIGEST=$({ printf 'attest-v1\0'; printf %s "$SPKI" | xxd -r -p; printf %s "$NONCE" | xxd -r -p; } | sha256sum | cut -d' ' -f1)
jq -r '.evidence.tdx[1]' answer.json | b64url > quote.bin
jq -r '.evidence.gpu[1]' answer.json | b64url > gpu.json
echo "digest      $DIGEST"
echo "REPORTDATA  $(dd if=quote.bin bs=1 skip=568 count=64 2>/dev/null)"
echo "GPU nonce   $(jq -r .nonce gpu.json)"
```

All three lines must show the same value. REPORTDATA sits at byte 568 of the
TDX quote (a 48-byte header, then the TD report, with REPORTDATA at offset
520). The code inside the enclave sets it and the CPU signs it, which
Step 4 checks; the GPUs sign their nonce, which Step 5 checks. Since the
digest covers your connection's key, evidence relayed from another server
does not match. The answer's own `spki_sha256` and `binding` fields should
also equal `$SPKI` and `$DIGEST`, but they are only a convenience: the
signed values carry the proof.

## Step 3. Get the Release Manifest and Check Its Signature

```bash
REL=$(jq -r .release.name answer.json)
curl -fsS "$STORE/releases/$REL.json" -o release.json
curl -fsS "$STORE/releases/$REL.json.sigstore.json" -o release.json.sigstore.json
cosign verify-blob --bundle release.json.sigstore.json \
  --certificate-identity "$CI_ID" --certificate-oidc-issuer "$CI_ISSUER" release.json
hosted release.json.sigstore.json
jq '.predicate.td' release.json
```

`cosign` must print `Verified OK`, and `hosted` must print `GitHub-hosted
runner: OK`. With the GitHub CLI you can instead run
`gh attestation verify release.json --repo vgallant-ai/vgain-private-compute
--signer-workflow vgallant-ai/vgain-private-compute/.github/workflows/release-manifests.yml
--deny-self-hosted-runners`, which checks the SLSA build provenance the same
workflow publishes for each manifest. A release manifest is an in-toto
statement that our release CI job builds from the release's source and signs
with Sigstore. The signing certificate names the job, and the signature is in
Sigstore's public Rekor log, so it cannot be made or changed quietly. The
manifest lists the release's measurements: MRTD (the virtual firmware),
MRCONFIGID (the measured launch configuration), RTMR0 to RTMR2 (the boot
chain, kernel and command line) and the TD attributes.

The same two files are attached to the GitHub Release named `$REL` in our
public repository, where GitHub keeps them unchangeable. To fetch them from
there instead of from our store:

```bash
GH=https://github.com/vgallant-ai/vgain-private-compute/releases/download/$REL
curl -fsSL "$GH/$REL.json" -o release.json
curl -fsSL "$GH/$REL.json.sigstore.json" -o release.json.sigstore.json
gh release verify-asset "$REL" release.json --repo vgallant-ai/vgain-private-compute
```

`gh release verify-asset` (GitHub CLI, signed in to any account) checks
GitHub's signed record of the release's files. The `cosign` check above
still applies to these files.

If you reviewed a particular release, compare `$REL` with its name.

## Step 4. Check the TDX Quote With Google's go-tdx-guest

```bash
go install github.com/google/go-tdx-guest/tools/check@v0.3.1
"$(go env GOPATH)/bin/check" -in quote.bin -inform bin \
  -get_collateral=true -check_crl=true \
  -report_data "$(printf %s "$DIGEST" | xxd -p -c 64)" \
  -mr_td "$(jq -r .predicate.td.mr_td release.json)" \
  -mr_config_id "$(jq -r .predicate.td.mr_config_id release.json)" \
  -td_attributes "$(jq -r .predicate.td.td_attributes release.json)" \
  -rtmrs "$(jq -r '.predicate.td | [.rtmr_0, .rtmr_1, .rtmr_2, ""] | join(",")' release.json)" \
  -quiet && echo "TDX quote: PASS"
```

It must print `TDX quote: PASS`; any other exit is a failure. The checker
also logs that it uses the Intel root certificate built into it; that is
expected. Google's checker:

* verifies the quote's signature and its certificate chain up to Intel's SGX
  root CA;
* fetches Intel's TCB information, quoting-enclave identity and revocation
  lists from Intel's Provisioning Certification Service, and checks the
  quote against them;
* checks that REPORTDATA is your digest from Step 2;
* checks that MRTD, MRCONFIGID, RTMR0 to RTMR2 and the TD attributes are the
  release's. The TD attributes have the debug bit off: a debug enclave can be
  read by the host, so it fails here.

RTMR3 is left empty because it is extended at run time and is not part of
the release.

Intel's own Quote Verification Library (part of Intel's open-source SGX/TDX
DCAP software) can check the same quote as a second opinion.

## Step 5. Check the GPUs With NVIDIA's Attestation Service

```bash
curl -fsS -X POST https://nras.attestation.nvidia.com/v4/attest/gpu \
  -H 'Content-Type: application/json' --data-binary @gpu.json -o nras.json
jq -r '.[0][1]' nras.json | cut -d. -f2 | b64url | jq '{eat_nonce, "x-nvidia-overall-att-result"}'
```

`eat_nonce` must be your digest and `x-nvidia-overall-att-result` must be
`true`. `gpu.json` is the GPUs' signed evidence, made for your digest; you
send it to NVIDIA yourself. NVIDIA's service checks the GPUs' measurements
against NVIDIA's reference values, that secure boot is on and debug is off,
and that the certificate chains are valid and not revoked. Its answer is a
JSON Web Token signed by NVIDIA; the per-GPU results follow the overall one.
To check NVIDIA's signature as well, verify the token with any JWT library
against `https://nras.attestation.nvidia.com/.well-known/jwks.json`.

If Steps 2 to 5 pass, the key that protects your connection lives in a
genuine Intel TDX enclave, out of debug mode, running the release our CI job
signed, with GPUs that NVIDIA's service affirms.

## Step 6. Rebuild the Model Disks (Optional)

```bash
jq '.predicate.model_disks[] | {role, hf_repo, hf_commit, fingerprint, modelwrap_version, modelwrap_sha256}' release.json
```

Each model disk names its source: a Hugging Face repository (`hf_repo`) at a
fixed commit (`hf_commit`). The weights are read-only disk images made with
Modelwrap (`github.com/tinfoilsh/modelwrap`, MIT licence), which packs that
repository at that commit into a reproducible EROFS image protected by
dm-verity. A disk's fingerprint is `<verity root hash>_<hash offset>_<filesystem UUID>`.
The root hash is part of the measured launch configuration (MRCONFIGID,
checked in Step 4), and the enclave opens the disk with dm-verity, which
checks every block it reads against that root: a disk with any other byte
cannot be read.

To check a fingerprint yourself, rebuild the disk with the Modelwrap release
the manifest names:

```sh
curl -fsSLO https://github.com/tinfoilsh/modelwrap/releases/download/v0.3.0/modelwrap
sha256sum modelwrap        # must equal the manifest's modelwrap_sha256
chmod +x modelwrap
./modelwrap --verify <hf_repo>@<hf_commit>
cat output/<hf_repo>/<hf_commit>.info   # must equal the manifest's fingerprint
```

Modelwrap downloads the whole model and packs it inside a pinned container
image, so this needs Docker and takes a while. Pass the fingerprint to
`vgain-attest check -model-fingerprint` to have every later check insist on
it.

## Step 7. Check the Certificate's Record in the Public Log (Optional)

The certificates are obtained from Google Trust Services (Let's Encrypt is
the backup CA) by our certificate broker,
which is itself an attested enclave. The broker records each certificate it
obtains in a statement signed with a key that only exists inside it, and
logs the statement in Sigstore's public Rekor log. This step finds your
connection's certificate there and follows the record back to the broker's
own attestation.

Find the record for your key and check that it is the one in Rekor:

```bash
curl -fsS "$STORE/index.json" -o index.json
jq --arg k "$SPKI" '.records[] | select(.type == "issuance" and .spki_sha256 == $k)' index.json
REC=$(jq -r --arg k "$SPKI" '.records[] | select(.type == "issuance" and .spki_sha256 == $k) | .record_sha256' index.json)
IDX=$(jq -r --arg k "$SPKI" '.records[] | select(.type == "issuance" and .spki_sha256 == $k) | .rekor_log_index' index.json)
curl -fsS "$STORE/sha256/$REC" -o issuance.json
jq -r .payload issuance.json | base64 -d > issuance.payload
echo "record   $(sha256sum < issuance.json | cut -d' ' -f1)  (must be $REC)"
echo "payload  $(sha256sum < issuance.payload | cut -d' ' -f1)"
echo "in Rekor $(curl -fsS "https://rekor.sigstore.dev/api/v1/log/entries?logIndex=$IDX" | jq -r '.[].body' | base64 -d | jq -r .spec.payloadHash.value)"
jq '{subject, slot: .predicate.slot, serial: .predicate.serial, names: .predicate.names, not_after: .predicate.not_after}' issuance.payload
echo "this certificate $(openssl x509 -in chain.pem -outform DER | sha256sum | cut -d' ' -f1)"
```

The two payload hashes must match. In the subject list, `tls-key` must be
your `$SPKI` and `certificate` the hash of the certificate you were served.

Check that the broker signed the record, and get the broker's key from its
genesis record (the first record a broker writes when it starts; a broker
that restarts writes a new one under the same name, so the issuance record
names its genesis by the hash of the broker's statement):

```bash
GSTMT=$(jq -r .predicate.genesis_statement_sha256 issuance.payload)
GREC=$(jq -r --arg s "$GSTMT" '.records[] | select(.type == "genesis" and .statement_sha256 == $s) | .record_sha256' index.json)
curl -fsS "$STORE/sha256/$GREC" -o genesis.json
jq -r .payload genesis.json | base64 -d > genesis.payload
jq -r .predicate.signing_key_spki genesis.payload | base64 -d | openssl pkey -pubin -inform DER -out broker.pem
# DSSE signatures cover "DSSEv1 <len(type)> <type> <len(payload)> <payload>"
pae() { t=$(jq -r .payloadType "$1"); jq -r .payload "$1" | base64 -d > "$1.p"; printf 'DSSEv1 %d %s %d ' ${#t} "$t" $(wc -c < "$1.p"); cat "$1.p"; }
for r in issuance genesis; do
  pae $r.json > $r.pae
  jq -r '.signatures[0].sig' $r.json | base64 -d > $r.sig
  printf '%-9s ' $r; openssl dgst -sha256 -verify broker.pem -signature $r.sig $r.pae
done
```

Both lines must print `Verified OK`. The genesis record's Rekor entry
(`rekor_log_index` of the genesis entry in `index.json`) can be compared the
same way as the issuance record's.

Last, check the broker's own attestation. The genesis record holds the
broker's statement (its release, its TLS key and its signing key) and the
answer the broker's enclave gave, bound with the same formula as Step 2,
using the broker's TLS key and the SHA-256 of its statement as the nonce:

```bash
jq -r .predicate.statement genesis.payload | base64 -d > broker-statement.json
echo "statement   $(sha256sum < broker-statement.json | cut -d' ' -f1)  (must be $GSTMT)"
jq '{release, signing_key, tls_spki_sha256}' broker-statement.json
echo "signing key $(jq -r .predicate.signing_key_spki genesis.payload | base64 -d | sha256sum | cut -d' ' -f1)"
curl -fsS "$STORE/sha256/$(jq -r .predicate.appraisal.attestation_sha256 genesis.payload)" -o broker-answer.json
B_SPKI=$(jq -r .tls_spki_sha256 broker-statement.json)
B_NONCE=$(sha256sum < broker-statement.json | cut -d' ' -f1)
B_DIGEST=$({ printf 'attest-v1\0'; printf %s "$B_SPKI" | xxd -r -p; printf %s "$B_NONCE" | xxd -r -p; } | sha256sum | cut -d' ' -f1)
jq -r '.evidence.tdx[1]' broker-answer.json | b64url > broker-quote.bin
echo "digest      $B_DIGEST"
echo "REPORTDATA  $(dd if=broker-quote.bin bs=1 skip=568 count=64 2>/dev/null)"
B_REL=$(jq -r .release broker-statement.json)
curl -fsS "$STORE/releases/$B_REL.json" -o broker-release.json
curl -fsS "$STORE/releases/$B_REL.json.sigstore.json" -o broker-release.json.sigstore.json
```

The statement's `signing_key.spki_sha256` must equal the `signing key` line,
and the two digest lines must match. Then check `broker-release.json`'s
signature with `cosign` as in Step 3, and `broker-quote.bin` with Google's
checker as in Step 4, using `$B_DIGEST` and `broker-release.json`'s
`.predicate.td` values. Last, the broker's release must accept the replica's:

```bash
jq --arg r "$REL" '.predicate.appraisal.accepted_replicas[] | select(.release == $r)' broker-release.json
```

It must print the replica release with the same MRTD, MRCONFIGID and RTMR0
to RTMR2 as `release.json`.

The broker checks every quote twice: with its own copy of Google's checker,
and with Trustee (the Confidential Containers project's attestation
service), which runs in an enclave of its own. Before each check, the broker
attested the Trustee enclave and connected only to the TLS key that
attestation binds. Both records keep that attestation, bound with the same
formula as Step 2 (the Trustee enclave's TLS key, and a fresh nonce from the
broker). Check it, and that the broker's release accepts the Trustee
release it names:

```bash
T_MRCONFIGID=$(jq -r .predicate.appraisal.trustee.enclave.measurements.mr_config_id issuance.payload)
T_REL=$(jq -r --arg m "$T_MRCONFIGID" '.predicate.appraisal.accepted_trustee[] | select(.mr_config_id == $m) | .release' broker-release.json)
curl -fsS "$STORE/releases/$T_REL.json" -o trustee-release.json
curl -fsS "$STORE/releases/$T_REL.json.sigstore.json" -o trustee-release.json.sigstore.json
cosign verify-blob --bundle trustee-release.json.sigstore.json \
  --certificate-identity "$CI_ID" --certificate-oidc-issuer "$CI_ISSUER" trustee-release.json
hosted trustee-release.json.sigstore.json
for r in genesis issuance; do
  jq .predicate.appraisal.trustee.enclave $r.payload > $r-trustee.json
  curl -fsS "$STORE/sha256/$(jq -r .attestation_sha256 $r-trustee.json)" -o $r-trustee-answer.json
  jq -r '.evidence.tdx[1]' $r-trustee-answer.json | b64url > $r-trustee.bin
  T_DIGEST=$({ printf 'attest-v1\0'; printf %s "$(jq -r .spki_sha256 $r-trustee.json)" | xxd -r -p; printf %s "$(jq -r .nonce $r-trustee.json)" | xxd -r -p; } | sha256sum | cut -d' ' -f1)
  "$(go env GOPATH)/bin/check" -in $r-trustee.bin -inform bin \
    -get_collateral=true -check_crl=true \
    -report_data "$(printf %s "$T_DIGEST" | xxd -p -c 64)" \
    -mr_td "$(jq -r .predicate.td.mr_td trustee-release.json)" \
    -mr_config_id "$(jq -r .predicate.td.mr_config_id trustee-release.json)" \
    -td_attributes "$(jq -r .predicate.td.td_attributes trustee-release.json)" \
    -rtmrs "$(jq -r '.predicate.td | [.rtmr_0, .rtmr_1, .rtmr_2, ""] | join(",")' trustee-release.json)" \
    -quiet && echo "$r: Trustee enclave PASS"
done
```

`cosign` must print `Verified OK`, `$T_REL` must not be empty, and both
records must print `Trustee enclave PASS`.

## Keep Using What You Checked

The check is about one key. To make sure later requests reach a key you
checked, pin it:

```bash
PIN=$(openssl x509 -in chain.pem -pubkey -noout | openssl pkey -pubin -outform DER | openssl dgst -sha256 -binary | base64)
echo "slot $(jq -r .release.slot answer.json), pin sha256//$PIN"
```

```sh
curl --pinnedpubkey "sha256//$PIN" -H "Authorization: Bearer $VGAIN_API_KEY" \
  https://<slot>.api.private.vgallant.ai/v1/models
```

If the server's key is not the pinned one, curl refuses the connection
before sending anything (exit code 90).

`api.private.vgallant.ai` may reach any replica, each with its own key. Either
use the replica's own name (its slot, for example
`r00.api.private.vgallant.ai`, which the same certificate covers), or check
every replica and pin all their keys at once
(`--pinnedpubkey 'sha256//<key 1>;sha256//<key 2>'`). A pin that stops
matching means the key changed, for example at a certificate renewal: check
again before you continue.

## Check an Answer Afterwards

Every successful answer also carries a signed receipt (AIR v1), with the
model, the release, and the SHA-256 of your exact request and answer. Its
signing key is bound into the enclave's quote with the same formula as
Step 2. [RECEIPTS.md](RECEIPTS.md) shows how to keep receipts and check
them later, with `vgain-attest receipt verify` or by hand.

## What a Pass Does Not Cover

* The release manifest tells you what our release CI job built from the
  release's source. [REPRODUCE.md](REPRODUCE.md) checks a release against
  that source: the programs rebuild byte for byte, every Python package
  equals a published wheel, and the policy and MRCONFIGID regenerate from
  the image digests.
* The TDX check uses Intel's collateral as Intel publishes it on the day you
  check. A platform Intel later finds vulnerable is caught by checking
  again.
* Intel TDX and NVIDIA confidential computing protect against the host's
  software and administrators. Physical attacks on the hardware are outside
  their threat model, as Intel and NVIDIA state.
* The endpoint rate-limits attestation requests; an API key raises the
  limit.
