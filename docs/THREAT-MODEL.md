# Threat Model

What VGAIN Private Compute protects, from whom, and what it does not. It is
written for customers and auditors. [VERIFY.md](VERIFY.md) shows how to check
each claim on a live endpoint, and [REPRODUCE.md](REPRODUCE.md) shows how to
check a release against this source.

## In One Paragraph

Your prompts and answers are decrypted only inside an Intel TDX enclave whose
GPU runs in NVIDIA confidential-computing mode. HTTPS ends inside that
enclave. We, the operator, run the servers but cannot read your prompts or
answers, your API key, or your cached context, and we cannot change what the
enclave runs without the change showing up in the checks you can make. We can
see that you use the service: when, how much, and from which network address.
We can also stop the service.

## What We Can and Cannot See

| | We can see | We cannot see |
|---|---|---|
| Your requests | Your network address, and when and how much encrypted data you send, at our load balancer | Prompts, answers, images, tool calls, system prompts |
| Your usage | One record per request: subscription, request ID, replica, status, whether it streamed, token counts (prompt, cached, answer), how long it waited and ran | Anything you wrote or got back |
| Your keys | The SHA-256 hash of each key, and the name you gave it | The key itself. It is made on your side, in your browser or with `vgain-attest key new` |
| The waiting line | While a GPU is full: which subscriptions wait there, each waiting request's estimated size in tokens, and how long it has waited | What the waiting requests say |
| Your cached context | That the cache exists | Its content. It stays in the enclave's encrypted memory, and only requests with your key can reuse it |
| The enclave's logs | Nothing. The policy stops the host reading container output, and the code never logs content | |

## The Parts and Whom They Trust

| Part | Where It Runs | Trusted? |
|---|---|---|
| Replica: TLS endpoint, API, vLLM, model disks | TDX enclave with one GPU in confidential-computing mode | Yes, through attestation. Its measurements are those of a published, signed release |
| Certificate broker | Its own TDX enclave, no GPU | Yes, through attestation. It gets a certificate only for a key that a passing quote binds |
| Trustee (attestation checker) | Its own TDX enclave | Cross-checked. The broker also checks every quote with Google's `go-tdx-guest` against Intel's data, and NVIDIA's service checks the GPUs |
| Load balancer | Ordinary host | No. It routes encrypted connections by name and never holds a key |
| Valkey (shared counters, key list copies, usage records) | Ordinary host | No. It holds no content. The key list it carries is signed, and enclaves refuse a list that is unsigned, older than the one they hold, or expired |
| Console (accounts, keys, billing) | Ordinary host | No. It signs the key list and reads usage records. It never sees a prompt or an answer |
| Evidence store and DNS | Ordinary hosts | No. Each record is also in Sigstore's public log, and anyone can watch DNS and certificate logs |

Each subscription has a home GPU, which we assign. A request that reaches
another replica is passed home over TLS, and only after the home enclave's
attestation was checked against the sending enclave's own measurements. A
subscription without a home is served where it lands.

Enclaves call each other (replica to replica, to the brokers and to the
Trustee) with TLS 1.3 only, with the hybrid post-quantum group
X25519MLKEM768 first, and the brokers and the Trustee accept nothing older.
The replica's public port also accepts TLS 1.2 for clients whose
platform TLS stops there, such as desktop apps built on the operating
system's TLS library. TLS 1.2 is limited to forward-secret ECDHE key
exchange with AEAD ciphers (RFC 9325), and such a connection has no
post-quantum key exchange. Either way the connection ends inside the
enclave, at the key that attestation binds. The API allows cross-origin
calls from any web page, because it authenticates by the bearer key the
caller sends and never by cookies.

## What the Operator Controls, and What That Allows

| We control | So we could | What limits it |
|---|---|---|
| The key list | Revoke your keys, or add a key to your subscription | An added key gets its own requests only. It cannot reach your cached context, because the cache is tied to each key |
| Which release runs | Deploy another release | Only a release signed by our public GitHub release workflow passes the checks, and every release is public and reproducible from this source |
| DNS and certificate authority records | Point the name elsewhere, or try to get a certificate outside the broker | CAA records allow only the broker's accounts. Any other certificate shows up in public certificate logs without a matching attestation record, and we watch for that. We retire such a certificate by revoking it through a broker release that names it, so the release shows what was revoked |
| Home GPUs, and the order of a full GPU's waiting line | Make your requests wait longer than others' | Availability only. The order decides only who goes next when room frees. It cannot admit more than the GPU has room for, reach a request's content, or shorten a request's own deadline. Without our order the line is first come, first served |
| The servers | Stop or slow the service | Nothing. Confidential computing protects secrecy, not availability |
| Billing | Change prices | Not a confidentiality matter. The context and answer limits are set by the enclave release |

## Attacks and What Stops Them

| Attack | What stops or shows it |
|---|---|
| We run a fake replica outside an enclave | It has no valid quote, so the broker issues it no certificate and your check fails |
| We change the replica's code or settings | Its measurements change. They no longer match a signed release, so the broker refuses it and your check fails |
| We sign a release ourselves | Only our GitHub workflow on a GitHub-hosted runner can sign. A signature from any other machine or workflow fails the check, and every signature is in Sigstore's public log |
| A host feeds old Intel data to the checkers | The checkers fetch Intel's data from Intel directly and refuse expired data |
| A host sets an enclave's clock back, so expired data, tokens or certificates look current | Each enclave checks its clock against Network Time Security servers (RFC 8915) run by three unrelated operators, whose answers the host cannot forge. Until two agree within 60 seconds, and again if a check finds the clock off, the replica refuses requests, the broker requests no certificate and Trustee refuses to check quotes |
| A server runs firmware with a known flaw | Both checkers enforce minimum firmware levels and raise them when Intel or NVIDIA publish fixes |
| Trustee is compromised | The broker's second, independent checker must also pass, and you can re-check every quote yourself |
| The broker is compromised | Every certificate it issues is logged with its quote, so a certificate for a key without a real quote is found by anyone who audits the log |
| The load balancer reads traffic | It only ever sees encrypted data. HTTPS ends inside the enclave |
| We change an answer, or invent one, after the fact | Each answer's receipt is signed in the enclave, with a key made there that never leaves it, over the SHA-256 of the exact request and answer bytes. A changed or invented answer has no valid receipt ([RECEIPTS.md](RECEIPTS.md)) |
| We claim a different model answered | The receipt names the model disk by its dm-verity root, which must be the main model disk of the release the enclave's quote proves it runs |
| Another customer probes your cached context through timing | The cache is separate for each key |

## Not Covered

* **Physical attacks on the hardware.** Intel TDX and NVIDIA confidential
  computing protect against the host's software and administrators, not
  against someone probing the memory bus.
* **Availability.** We can stop the service, and so can anyone who disrupts
  it.
* **Traffic metadata.** Network addresses, timing and sizes are visible
  outside the enclave, as for any HTTPS service.
* **Your own devices.** A key or a prompt taken from your machine is not
  protected by the service.
* **Flaws in Intel or NVIDIA hardware or firmware** that the vendors have not
  yet found or fixed. We follow their advisories (see
  [ADVISORIES.md](ADVISORIES.md)).
* **What the model says.** The model is open weights. Each release manifest
  names the repository and commit its model disks were built from, so you can
  rebuild them ([VERIFY.md](VERIFY.md), Step 6). The service does not vouch
  for the model's answers.
* **Plain HTTPS clients check nothing when they connect.** A client that
  does not run the check trusts the certificate, and misuse is found only
  afterwards through the public logs. Run `vgain-attest`, or pin a key you
  have checked, to be sure before you send anything.

## Report a Problem

See [SECURITY.md](../SECURITY.md).
