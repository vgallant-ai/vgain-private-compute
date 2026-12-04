# VGAIN Private Compute

The code that runs inside the enclaves of VGAIN Private Compute, an
OpenAI-compatible inference API where prompts and answers are decrypted only
inside Intel TDX enclaves with NVIDIA GPUs in confidential-computing mode.

It is published so that anyone can check what the service runs. You can read
it, build it, and compare what it builds with the measurements a live
endpoint reports.

## Start Here

* **Check a live endpoint:** [vgain-attest](https://github.com/vgallant-ai/vgain-attest)
  does it in one command. [docs/VERIFY.md](docs/VERIFY.md) does the same by
  hand, with public tools only.
* **Keep proof of each answer:** every answer carries a signed AIR receipt
  naming the model and the enclave. [docs/RECEIPTS.md](docs/RECEIPTS.md)
  shows how to keep and check them, for records, audits and disputes.
* **Check a release against this source:** [docs/REPRODUCE.md](docs/REPRODUCE.md).
* **What is protected, and what is not:** [docs/THREAT-MODEL.md](docs/THREAT-MODEL.md).
* **Security advisories we follow:** [docs/ADVISORIES.md](docs/ADVISORIES.md).
* **Report a vulnerability:** [SECURITY.md](SECURITY.md).

## What Is Here

| Path | What It Is |
|---|---|
| `cmd/vpc-term` | The replica's TLS endpoint and API: key check, limits, queue, usage counts, and the New Key and Playground pages |
| `cmd/vpc-broker` | The certificate broker: checks each replica's quote twice and only then gets it a certificate |
| `cmd/vpc-trustee` | The front of the Trustee attestation checker, in its own enclave |
| `cmd/vpc-appraise`, `cmd/vpc-caa`, `cmd/vpc-foreign`, `cmd/vpc-keylist` | Operator tools for appraisal, CAA records, certificates and the key list |
| `internal/` | The packages they share: quote and GPU evidence checks, TLS identity, key list, proxy, answer receipts (`internal/air`), records |
| `image/` | How each enclave image is built, and the checks REPRODUCE.md runs on it |
| `deploy/` | How each release's workload, agent policy and initdata are made |
| `releases/` | One directory per release: its source commit and the measurements a quote must carry |
| `tools/` | The release manifest generator, the certificate log auditor, and the monitor |
| `.github/workflows/release-manifests.yml` | The only thing that can sign a release manifest |

## License

Verify-only. You may read, build and run this code to audit it and to verify
our releases, and publish what you find. Other use or redistribution needs
our written permission. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

The checker, [vgain-attest](https://github.com/vgallant-ai/vgain-attest), is
Apache License 2.0.
