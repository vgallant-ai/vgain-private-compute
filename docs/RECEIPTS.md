# Answer Receipts

Every successful answer from VGAIN Private Compute comes with a signed
receipt. The receipt records which model answered, in which attested
enclave, under which release, and the SHA-256 hashes of the exact request
and answer bytes. It is signed with a key that is created inside the enclave
and never leaves it, so neither you nor we can make or change a receipt
afterwards.

Receipts are for record keeping, audits and disputes. Store each one with
the request and the answer. Months later, you, an auditor, a regulator or the
other side of a dispute can check, without trusting us:

* that this answer, byte for byte, came out of this service for this
  request;
* which model produced it: the receipt names the model's disk by its
  dm-verity root, which the release manifest ties to a published model
  repository and commit that anyone can rebuild;
* that the enclave that signed it passed the same checks as
  [VERIFY.md](VERIFY.md): a genuine Intel TDX enclave, a release our CI job
  signed, GPUs in confidential-computing mode, and a certificate in the
  public log.

## The Format

Receipts follow AIR v1, the Attested Inference Receipt format of the
Internet-Draft
[draft-tsyrulnikov-rats-attested-inference-receipt](https://datatracker.ietf.org/doc/draft-tsyrulnikov-rats-attested-inference-receipt/)
(profile `https://spec.cyntrisec.com/air/v1`). A receipt is a COSE_Sign1
message (RFC 9052) signed with Ed25519 (RFC 8032), carrying a CBOR Web Token
(RFC 8392) with Entity Attestation Token claims (RFC 9711), in deterministic
CBOR (RFC 8949). Any COSE library can read it. Our implementation passes the
conformance vectors the draft's author publishes, byte for byte.

Every receipt is also signed a second time, with **ML-DSA-65**, a
post-quantum signature (FIPS 204). That signature is a COSE countersignature
(RFC 9338, version 2, CBOR tag 19) with algorithm -49 (ML-DSA-65 in COSE,
RFC 9964), over the receipt's protected header, its claims and its Ed25519
signature. It travels next to the receipt, not inside it: AIR v1 allows
only Ed25519 and an empty unprotected header, so the receipt itself stays a
plain AIR v1 receipt that any AIR tool can read.

Be aware:

* **AIR is an individual Internet-Draft, not an IETF standard.** It has not
  been adopted by a working group and may change. Every receipt names the
  profile it follows, and `vgain-attest` will keep verifying v1 receipts.
* **The post-quantum signature protects the receipt, not the attestation
  behind it.** Ed25519 could be forged by a large enough quantum computer;
  ML-DSA-65 is designed to resist one, so a receipt checked with both stays
  sound. But the Intel and NVIDIA signatures that prove the enclave is
  genuine are still classical (ECDSA) today. Check each receipt when you get
  it and keep that result (see [Keep Records](#keep-records)): your record
  from the day is what shows the enclave was genuine then.
* **Binding the ML-DSA-65 key is our own construction.** The signature
  format is the standards above; the way its key is tied into the Intel
  quote (format `air-key-v2`, below) is ours, as the draft allows. Releases
  up to vpc-2026.12.04-3 sign with Ed25519 only (format `air-key-v1`).
* **The receipt's measurements are the CPU enclave's** (Intel TDX MRTD and
  RTMR0 to RTMR3), as the draft defines. The GPU evidence is in the
  attestation document the receipt points to, and the check below verifies
  it with NVIDIA's attestation service.

## What a Receipt Says

| Claim | What it holds |
|---|---|
| `iss` | The service name, `api.private.vgallant.ai` |
| `iat` | When the receipt was signed (the enclave's clock, which it checks against Network Time Security servers) |
| `cti` | The receipt ID, a random UUID. It is also in the `AIR-Receipt-Id` header |
| `eat_nonce` | Your `AIR-Nonce`, if you sent one |
| `model_id`, `model_version` | The model's name, and the repository and commit its weights were built from |
| `model_hash` | The dm-verity root of the model disk the enclave mounts read-only. Release manifests list it as the main model disk's `verity_root_sha256` |
| `request_hash` | SHA-256 of the request body the enclave received |
| `response_hash` | SHA-256 of the answer body the enclave sent (for a stream, every byte before the receipt line) |
| `attestation_doc_hash` | SHA-256 of the Intel TDX quote that binds the receipt key. It names the enclave that signed |
| `enclave_measurements` | That quote's MRTD and RTMR0 to RTMR3 |
| `policy_version` | The release the enclave runs |
| `sequence_number` | Counts the receipts this enclave has signed since it started |
| `execution_time_ms` | How long the answer took, in milliseconds |
| `memory_peak_mb` | Always 0, which the draft defines as "not measured" |
| `security_mode` | `production`, or `evaluation` for a test enclave. A receipt from a test enclave proves nothing about production |

Receipts carry no customer identity: not your API key, not your account.
Your own records tie a receipt to you.

## Get a Receipt

**A single answer.** The receipt is in the `AIR-Receipt` header
(base64url, no padding), its ML-DSA-65 countersignature in `AIR-Receipt-PQ`
(about 4.4 KB), and its ID in `AIR-Receipt-Id`:

```bash
API=https://api.private.vgallant.ai
printf '%s' '{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"Hello"}]}' > request.json
curl -fsS "$API/v1/chat/completions" \
  -H "Authorization: Bearer $VGAIN_API_KEY" -H "Content-Type: application/json" \
  -H "AIR-Attestation: include" \
  --data-binary @request.json -D headers.txt -o answer.json
grep -i '^air-receipt:' headers.txt | cut -d' ' -f2 | tr -d '\r' > receipt.txt
grep -i '^air-receipt-pq:' headers.txt | cut -d' ' -f2 | tr -d '\r' > receipt-pq.txt
```

Send the body with `--data-binary`, which sends the file's bytes as they
are, and save the answer with `-o`, which saves the bytes as they came. The
hashes are of those exact bytes, so a body reformatted on either side no
longer matches.

**A stream.** The receipt and its countersignature come as Server-Sent
Events comment lines just before the stream's end:

```
data: {...last chunk...}

: air-attestation {...the enclave's attestation document...}

: air-receipt <base64url receipt>

: air-receipt-pq <base64url ML-DSA-65 countersignature>

data: [DONE]
```

`response_hash` covers every byte of the stream before the `: air-receipt`
line. SSE clients ignore comment lines, so existing code keeps working. A
stream that waits more than 15 seconds for the model also carries
`: keep-alive` comment lines, which keep the connection open and are covered
like every other byte. To check the receipt, save the raw stream:

```bash
printf '%s' '{"model":"muse-glimmer-1.5","stream":true,"messages":[{"role":"user","content":"Hello"}]}' > request.json
curl -fsSN "$API/v1/chat/completions" \
  -H "Authorization: Bearer $VGAIN_API_KEY" -H "Content-Type: application/json" \
  -H "AIR-Attestation: include" \
  --data-binary @request.json -o stream.txt
```

**The attestation document with the answer (optional, recommended for
records).** A receipt names the enclave that signed it by the hash of that
enclave's attestation document, as the draft specifies, and does not carry
the document itself. Send `AIR-Attestation: include`, as above, and the
answer carries the document too, so one saved file holds everything a check
needs: in a single answer, the top-level field `air_attestation`; in a
stream, the `: air-attestation` line. Either way it sits inside what
`response_hash` covers. It adds about 30 KB to each answer. Without the
header, `vgain-attest` fetches the document from the service, which keeps it
for 7 days after the enclave stops. Any other value of the header is refused
with HTTP 400 `invalid_air_attestation`.

**With the OpenAI Python SDK.** Ask for the raw response to keep the exact
bytes and the headers:

```python
import os
from openai import OpenAI

client = OpenAI(base_url="https://api.private.vgallant.ai/v1", api_key=os.environ["VGAIN_API_KEY"],
                default_headers={"AIR-Attestation": "include"})
raw = client.chat.completions.with_raw_response.create(
    model="muse-glimmer-1.5", messages=[{"role": "user", "content": "Hello"}])
completion = raw.parse()                       # use it as usual
open("request.json", "wb").write(raw.http_response.request.content)
open("answer.json", "wb").write(raw.http_response.content)
open("receipt.txt", "w").write(raw.headers["AIR-Receipt"])
open("receipt-pq.txt", "w").write(raw.headers["AIR-Receipt-PQ"])
```

For a stream, use `with_streaming_response` and write every chunk of
`iter_bytes()` to `stream.txt`.

**Your own nonce (optional).** Send `AIR-Nonce: <hex>` (8 to 64 bytes) with a
request, and the receipt carries it as `eat_nonce`. Use it to tie a receipt
to your own records, for example the SHA-256 of your case number. A
malformed nonce is refused with HTTP 400 `invalid_air_nonce` before the
model runs.

## Check a Receipt

```bash
vgain-attest receipt verify -request request.json -response answer.json \
  -pq receipt-pq.txt -save-doc receipt-doc.json receipt.txt
# a stream:
vgain-attest receipt verify -request request.json -sse stream.txt -save-doc receipt-doc.json
```

`vgain-attest` (see its [README](https://github.com/vgallant-ai/vgain-attest))
reads the receipt's `attestation_doc_hash` and takes the signing enclave's
document from `-doc`, else from the answer (if you sent
`AIR-Attestation: include`), else from
`GET /v1/air/attestation?doc=<attestation_doc_hash>`. It checks:

| Check | Passes when |
|---|---|
| `receipt` | The COSE signature verifies with the document's receipt key (strict Ed25519: canonical, no small-order points), and every claim is well formed, in deterministic CBOR, with no unknown claims, as the draft's four verification layers require |
| `pq-signature` | The ML-DSA-65 countersignature verifies over this receipt with the document's `receipt_key_pq`. When the document has that key, a missing countersignature **fails**: otherwise removing it would quietly downgrade the receipt to Ed25519 alone. Older enclaves (`air-key-v1`) have no such key, and the check is not shown |
| `request`, `response` | Your files hash to the receipt's `request_hash` and `response_hash`. Without the files, these show `NOT GIVEN` |
| `receipt-key` | The document's TDX quote was made for these receipt keys: its attest-v1 nonce is `SHA-256("air-key-v2" 0x00 <Ed25519 key, 32 bytes> <ML-DSA-65 key, 1952 bytes>)` (older enclaves: `SHA-256("air-key-v1" 0x00 <Ed25519 key>)`), and the quote's SHA-256 is the receipt's `attestation_doc_hash` |
| `measurements` | The receipt's MRTD and RTMRs are the quote's, byte for byte |
| `tls-key` to `transparency` | The six checks of `vgain-attest check` ([VERIFY.md](VERIFY.md)) on that same quote, with the certificate our attested broker issued for the enclave's TLS key |
| `model` | `model_hash` is the dm-verity root of the main model disk in the signed manifest of the release the enclave runs, and `policy_version` is that release |

Exit code 0 means every check passed. 1 means a check failed. 3 means it
passed with a waiver, for example a test enclave's receipt accepted with
`-allow-evaluation`. Add `-nonce <hex>` to require your `AIR-Nonce`,
`-max-age 24h` to refuse older receipts, and `-json` for a result to file.

The same checks run in your browser at
[vgallant-ai.github.io/vgain-attest](https://vgallant-ai.github.io/vgain-attest/#answer):
paste the receipt and its post-quantum signature, add the request and answer
files, and save the document and the result it shows. Every answer in the
Playground has a **Check This Answer** link that opens it with both filled
in, and **Save Request** and **Save Answer** for the exact bytes the receipt
covers (the saved answer holds the receipts and the attestation document). The page is a
convenience: it cannot see which certificate your connection used, and you
trust the code GitHub Pages serves (its README says how to check that). For
records you rely on, run `vgain-attest` yourself.

The receipt keys are bound the same way as the TLS key, with the attest-v1
formula of [VERIFY.md](VERIFY.md) Step 2 and a nonce anyone can recompute.
So one quote, signed by the CPU, covers the enclave's TLS key, both receipt
keys and its GPUs.

## Keep Records

For each answer, keep:

* `request.json`, and `answer.json` or `stream.txt`;
* `receipt.txt` and `receipt-pq.txt` (a stream holds both already);
* the `vgain-attest receipt verify -json` output from when you got the
  answer.

And once for each signing enclave, keep `receipt-doc.json` (from
`-save-doc`), unless your answers carry it (`AIR-Attestation: include`).
Every receipt from the same enclave start names the same document, so one
copy serves thousands of receipts.

Check each receipt when you receive it and keep that result. The Intel TDX
check uses Intel's collateral as Intel publishes it on the day you check. If
Intel later declares a platform out of date, a check made then fails even
for receipts that were sound when they were signed; your result from the
day shows they were. The service serves an enclave's document for up to
7 days after the enclave stops, so save it with `-save-doc` rather than
relying on fetching it later. The certificate and broker records stay in our public
evidence store, and their hashes in Sigstore's append-only Rekor log.

## Settle a Dispute

Suppose a counterparty says the service never gave a certain answer, or
gave a different one. Hand them `request.json`, `answer.json` (or
`stream.txt`), `receipt.txt`, `receipt-pq.txt` and `receipt-doc.json`, and
they run:

```bash
vgain-attest receipt verify -doc receipt-doc.json -request request.json -response answer.json \
  -pq receipt-pq.txt receipt.txt
```

or follow [Check Without Our Tool](#check-without-our-tool). A pass shows
that the enclave signed for those exact bytes. Change one byte of the
answer, and `response` fails. A receipt cannot be made outside the
enclave, because the key exists only there: not by you, not by the other
side, and not by us.

## What a Receipt Does Not Prove

* **That the answer is right.** The receipt proves where an answer came
  from, not that it is true. The model's output is the model's.
* **Who sent the request.** Receipts carry no customer identity. Keep your
  own records of who asked.
* **That nothing else was asked.** Sequence numbers count every customer's
  answers on that enclave, so a gap is someone else's request, not a missing
  one of yours.
* **The GPU's state at the moment of the answer.** The GPU evidence is from
  when the enclave started and bound its receipt key; it is not repeated for
  each answer.
* **Anything about a test enclave.** `security_mode` `evaluation` receipts
  come from test enclaves and are refused unless you pass
  `-allow-evaluation`.

## Check Without Our Tool

With Python 3 and the `cbor2` and `cryptography` packages (a `cryptography`
release with ML-DSA support; version 50 has it):

```python
# air_check.py receipt.txt receipt-pq.txt receipt-doc.json [request.json] [answer.json]
# (receipt-pq.txt: "-" for an air-key-v1 enclave, which has none)
import base64, hashlib, json, sys
import cbor2
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

def b64url(s):
    s = s.strip()
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))

receipt = b64url(open(sys.argv[1]).read())
doc = json.load(open(sys.argv[3]))
msg = cbor2.loads(receipt)
assert isinstance(msg, cbor2.CBORTag) and msg.tag == 18, "not a COSE_Sign1"
prot, unprot, payload, sig = msg.value
assert prot == bytes.fromhex("a2012703183d"), "protected header is not alg EdDSA, cty 61"
assert unprot == {}, "unprotected header is not empty"
key = bytes.fromhex(doc["receipt_key"])
Ed25519PublicKey.from_public_bytes(key).verify(sig, cbor2.dumps(["Signature1", prot, b"", payload]))
print("signature   OK")

if doc["format"] == "air-key-v2":
    from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PublicKey
    pq_key = bytes.fromhex(doc["receipt_key_pq"])
    cs = cbor2.loads(b64url(open(sys.argv[2]).read()))
    assert isinstance(cs, cbor2.CBORTag) and cs.tag == 19, "not a COSE_Countersignature"
    cprot, cunprot, csig = cs.value
    assert cprot == bytes.fromhex("a1013830") and cunprot == {}, "not alg ML-DSA-65 (-49)"
    tbs = cbor2.dumps(["CounterSignatureV2", prot, cprot, b"", payload, [sig]])
    MLDSA65PublicKey.from_public_bytes(pq_key).verify(csig, tbs)
    print("pq signature OK")
    key_nonce = hashlib.sha256(b"air-key-v2\x00" + key + pq_key).hexdigest()
else:
    key_nonce = hashlib.sha256(b"air-key-v1\x00" + key).hexdigest()

c = cbor2.loads(payload)
h = lambda k: c[k].hex()
quote = b64url(doc["attestation"]["evidence"]["tdx"][1])
print("profile    ", c[265])
print("receipt    ", c[7].hex(), "signed", c[6], "by", c[1])
print("model      ", c[-65537], c[-65538], "hash", h(-65539))
print("release    ", c[-65544], "mode", c[-65548], "sequence", c[-65545])
print("doc hash   ", h(-65542) == hashlib.sha256(quote).hexdigest() and "OK" or "MISMATCH")
print("key nonce  ", key_nonce == doc["attestation"]["nonce"] and "OK" or "MISMATCH", key_nonce)
m, body = c[-65543], quote[48:]
same = m["pcr0"] == body[136:184] and all(m[f"pcr{i+1}"] == body[328+48*i:376+48*i] for i in range(4))
print("measurements", same and "OK" or "MISMATCH")
for i, k in ((4, -65540), (5, -65541)):
    if len(sys.argv) > i:
        ok = hashlib.sha256(open(sys.argv[i], "rb").read()).hexdigest() == h(k)
        print(("request    ", "response   ")[i - 4], ok and "OK" or "MISMATCH")
```

Every line must say OK. For a stream, pass a file holding the bytes of
`stream.txt` before the `: air-receipt` line as the answer, the
`: air-receipt` and `: air-receipt-pq` line values as the receipts, and the
`: air-attestation` line value (if present) as the document. The ML-DSA-65
signature can also be checked with OpenSSL 3.5 or later: write the
`tbs` bytes, the signature and the key (as DER: the 22 bytes
`308207b2300b0609608648016503040312038207a100` then the 1952-byte key) to
files and run
`openssl pkeyutl -verify -pubin -keyform DER -inkey pq.der -rawin -in tbs.bin -sigfile sig.bin`. This checks the
receipt and its tie to the quote; the draft's stricter rules (deterministic
encoding, no unknown claims, no small-order keys) are checked by
`vgain-attest`.

Then check the enclave with [VERIFY.md](VERIFY.md), using the document in
place of Step 1:

```bash
STORE=https://transparency.vgallant.ai
jq .attestation receipt-doc.json > answer.json
NONCE=$(jq -r .key_nonce receipt-doc.json)
SPKI=$(jq -r .spki_sha256 answer.json)
curl -fsS "$STORE/index.json" -o index.json
REC=$(jq -r --arg k "$SPKI" '[.records[] | select(.type == "issuance" and .spki_sha256 == $k)] | max_by(.time) | .record_sha256' index.json)
curl -fsS "$STORE/sha256/$REC" | jq -r .payload | base64 -d > issuance.payload
curl -fsS "$STORE/sha256/$(jq -r .predicate.chain_sha256 issuance.payload)" -o chain.pem
```

Now run Steps 2 to 7 as written. In Step 3, the main model disk's
`verity_root_sha256` must be the receipt's `model_hash`, and the release
must be its `policy_version`.
