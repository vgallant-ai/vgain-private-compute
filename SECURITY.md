# Security Policy

## Report a Vulnerability

Email **security@vgallant.ai**, or use **Report a vulnerability** on this
repository's Security tab (GitHub private vulnerability reporting). Please
don't open a public issue.

Tell us:

* what is affected (a release name, a file, or the public endpoint);
* how to reproduce it, and what you saw;
* how you would like to be credited, if at all.

## What Happens Next

* We acknowledge your report within **3 business days**.
* We send a first assessment within **10 business days**.
* We aim to fix it and publish an advisory within **90 days** of your report,
  sooner for anything that exposes customer data. We agree the publication
  date with you, and credit you unless you ask us not to.

## In Scope

* Anything that would let us, as the operator, or anyone else read prompts,
  answers or keys, or change what the enclaves run without customers seeing
  it: the enclave code, the attestation and certificate chain, the release
  signing, and the checks in [docs/VERIFY.md](docs/VERIFY.md).
* The public endpoints of the service.
* [vgain-attest](https://github.com/vgallant-ai/vgain-attest), the checker.

## Out of Scope

* Load, flooding or other denial-of-service tests.
* Social engineering, and physical attacks on our facilities.
* Findings that need a compromised customer device.
* Vulnerabilities in Intel TDX, NVIDIA confidential computing or other
  third-party components: please report those to their vendors. Tell us too,
  if they affect this service.

## Testing in Good Faith

If you follow this policy, use only your own account and data, and stop and
report as soon as you see data that isn't yours, we will not pursue legal
action against you for your research.

See [docs/THREAT-MODEL.md](docs/THREAT-MODEL.md) for what the service
protects and what it does not.
