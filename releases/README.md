# Releases

One directory per release, `releases/<release>/`, committed after the release
is deployed:

* `release.json`: the kind (replica, broker or trustee), the deploy
  directory, the source commit and the measurements a quote must carry;
* for a replica up to vpc-2026.12.04-4, `wheels.list`: every Python package's
  published wheel (later replicas are built on the vLLM project's image, pinned
  by digest in their Dockerfile; see docs/REPRODUCE.md);
* for a replica from vpc-2026.12.06-1, `SOFTWARE`: its software disk's base
  image, root hash, hash offset, size and the tool versions that built it
  (`image/build-software.sh`);
* for a broker, `accept.json` and `trustee-accept.json`.

Each push that changes this directory runs
`.github/workflows/release-manifests.yml`, which signs a manifest for every
release. See [docs/REPRODUCE.md](../docs/REPRODUCE.md).

A broker manifest names each replica and Trustee release it accepts only if
that release is recorded here when the manifest is signed. So a replica
release that a new broker release accepts is recorded with that broker
release, even before the replica is deployed, with the measurements from its
dry run: MRCONFIGID is the SHA-384 of its initdata, and MRTD and RTMR0-2 are
fixed by Kata for the TD's size. When it is deployed, check that its live
quote carries them.

A broker manifest describes the appraisal code at its image's commit, so it
can be built only while `main` has that same code. When a new broker release
changes that code, the previous broker release's directory is removed here
as the new one is recorded. Its signed manifest stays on its GitHub Release
and in the evidence store, and rebuilds byte for byte at the commit it names.
