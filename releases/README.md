# Releases

One directory per release, `releases/<release>/`, committed after the release
is deployed:

* `release.json`: the kind (replica, broker or trustee), the deploy
  directory, the source commit and the measurements a quote must carry;
* for a replica, `wheels.list`: every Python package's published wheel;
* for a broker, `accept.json` and `trustee-accept.json`.

Each push that changes this directory runs
`.github/workflows/release-manifests.yml`, which signs a manifest for every
release. See [docs/REPRODUCE.md](../docs/REPRODUCE.md).
