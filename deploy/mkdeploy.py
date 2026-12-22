#!/usr/bin/env python3
"""Write the Kubernetes objects for VGAIN Private Compute.

  mkdeploy.py base  <out.yaml>                        namespace, Valkey, model-disk PVs/PVCs, slot Service
  mkdeploy.py slots <out.yaml> <image@digest> <release> <keylist pub> [--twin]
  mkdeploy.py as    <out.yaml>                        Trustee Attestation Service (verify only, plain pod; superseded)
  mkdeploy.py trustee <out.yaml> <image@digest> <release>
                                                      Trustee in its own enclave: the Attestation Service
                                                      (127.0.0.1 only) and the vpc-trustee front
  mkdeploy.py broker <out.yaml> <image@digest> <release> <accept.json> <trustee-accept.json>
                     [--slots r00,r01] [--prod] [--revoke <revoke.json>]
  mkdeploy.py haproxy <out.yaml>                      entry point on :443 and :30450 (untrusted, host network)

"slots" writes the StatefulSet (vpc-slot, 2 replicas; or vpc-twin, 1
replica, for the exec-allowed debug twin). Every value the enclave trusts is a
literal env value, so genpolicy pins it and initdata measures it. The Valkey
password is a mounted Secret file and is not measured (Valkey is untrusted).
"""
import json, os, sys

NS = "vpc"
# The node that holds the model disks, Valkey and the entry point (base, as,
# haproxy). Those objects are outside the enclaves and are not measured.
NODE = os.environ.get("VPC_NODE", "")
DISKS = {  # role: (loop device, size bytes, root hash, hash offset, volume name)
    # The software disk (image/build-software.sh): the vLLM image's /usr/local
    # with the kernels and plugins, mounted at /usr/local. Named after its release.
    "sw": ("/dev/loop68", 23962279936, "1e2eb10377a85da5bdd27b0fc9af2dcba0397c120b762f97a2bea7e62daecd05", 23775059968, "vpc-sw-20261221-1"),
    # Modelwrap v0.3.0. meta-models/Muse-Glimmer-1.5-30B-NVFP4 and its DFlash
    # drafter. Each volume is named after its model, so the previous release's
    # disks stay attached while the slots roll over one at a time.
    "main": ("/dev/loop67", 17567420416, "a3537a1b81e26fbecd5d299fb1b43fba164fa948beeadec465081793371207dc", 17430159360, "vpc-mgmain"),
    "draft": ("/dev/loop66", 1885016064, "2f9f122b59814e293aec2386167deeb46143bb62ed6239079253446a77ac93ed", 1870278656, "vpc-mgdraft"),
}
# AIR receipts name the weights by repository@commit (model_version); the
# hash they carry is DISKS["main"]'s root hash (model_hash).
MODEL_VERSION = "meta-models/Muse-Glimmer-1.5-30B-NVFP4@10be8b0abc62ea899ac715f7d9ad29517b203604"
VALKEY_IMAGE = "valkey/valkey:9.1.4-alpine@sha256:56729e68bdda139cbd3f6a2538683dc3523325fc5711ea1a379938f1b37893f0"
# Kata TDX sizes the enclave statically: TD RAM = default_memory + limit.
# The host bills the TD's private pages to the pod cgroup as the guest
# touches them, and the cgroup max is limit + the RuntimeClass overhead
# (10 GiB). qemu's own memory comes on top (3.6 GiB measured 2 Dec: anon 1.3,
# kernel 1.9, secure page tables 0.4). With 8 GiB default memory a fully
# touched TD crossed the max and the host OOM-killed qemu; 2 GiB leaves
# 8 GiB of headroom, so a TD that runs out meets the guest's OOM killer.
# From vpc-2026.12.06-1 the TD is 184 GiB: 20 users at 256K with HiSparse
# (serve.sh) peaked at 168.7 GiB of the guest's 179.9 under the worst-case
# mixed load of 6 Dec 2026.
TD_LIMIT = "182Gi"
TD_BASE_MIB = "2048"

def base():
    node = {"required": {"nodeSelectorTerms": [{"matchExpressions": [
        {"key": "kubernetes.io/hostname", "operator": "In", "values": [NODE]}]}]}}
    out = [{"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": NS}}]
    for dev, size, _, _, n in DISKS.values():
        out.append({"apiVersion": "v1", "kind": "PersistentVolume",
                    "metadata": {"name": n, "labels": {"app.kubernetes.io/part-of": "vpc"}},
                    "spec": {"capacity": {"storage": str(size)}, "volumeMode": "Block",
                             "accessModes": ["ReadOnlyMany"], "persistentVolumeReclaimPolicy": "Retain",
                             "storageClassName": "", "claimRef": {"namespace": NS, "name": n},
                             "local": {"path": dev}, "nodeAffinity": node}})
        out.append({"apiVersion": "v1", "kind": "PersistentVolumeClaim",
                    "metadata": {"name": n, "namespace": NS},
                    "spec": {"volumeMode": "Block", "accessModes": ["ReadOnlyMany"], "storageClassName": "",
                             "volumeName": n, "resources": {"requests": {"storage": str(size)}}}})
    out.append({"apiVersion": "apps/v1", "kind": "Deployment", "metadata": {"name": "valkey", "namespace": NS},
                "spec": {"replicas": 1, "strategy": {"type": "Recreate"},
                         "selector": {"matchLabels": {"app": "valkey"}},
                         "template": {"metadata": {"labels": {"app": "valkey"}}, "spec": {
                             "nodeSelector": {"kubernetes.io/hostname": NODE},
                             "containers": [{"name": "valkey", "image": VALKEY_IMAGE,
                                             "args": ["--requirepass", "$(VALKEY_PASSWORD)", "--appendonly", "yes",
                                                      "--save", "", "--dir", "/data", "--maxmemory", "2gb",
                                                      "--maxmemory-policy", "noeviction"],
                                             "env": [{"name": "VALKEY_PASSWORD", "valueFrom": {"secretKeyRef": {
                                                 "name": "valkey-auth", "key": "password"}}}],
                                             "ports": [{"containerPort": 6379}],
                                             "volumeMounts": [{"name": "data", "mountPath": "/data"}],
                                             "resources": {"requests": {"cpu": "250m", "memory": "256Mi"},
                                                           "limits": {"memory": "3Gi"}}}],
                             "volumes": [{"name": "data", "hostPath": {"path": "/srv/vpc/valkey",
                                                                        "type": "DirectoryOrCreate"}}]}}}})
    out.append({"apiVersion": "v1", "kind": "Service", "metadata": {"name": "valkey", "namespace": NS},
                "spec": {"selector": {"app": "valkey"}, "ports": [{"port": 6379, "targetPort": 6379}]}})
    out.append({"apiVersion": "v1", "kind": "Service", "metadata": {"name": "vpc-slot", "namespace": NS},
                "spec": {"clusterIP": "None", "selector": {"app": "vpc-slot"},
                         "ports": [{"name": "https", "port": 8443, "targetPort": 8443}]}})
    return out

def slots(image, release, pub, twin):
    name = "vpc-twin" if twin else "vpc-slot"
    env = [{"name": "VPC_KEYLIST_PUB", "value": pub},
           {"name": "VPC_RELEASE", "value": release},
           {"name": "VPC_DOMAIN", "value": "api.private.vgallant.ai"},
           {"name": "VPC_SLOTS", "value": "t00" if twin else "r00,r01"},
           {"name": "VPC_VALKEY", "value": "valkey.vpc.svc.cluster.local:6379"},
           {"name": "VPC_VALKEY_PASSWORD_FILE", "value": "/run/vpc/valkey/password"},
           {"name": "VPC_MODEL_VERSION", "value": MODEL_VERSION},
           # receipts from the test twin say "evaluation", so no production
           # policy accepts them
           {"name": "VPC_SECURITY_MODE", "value": "evaluation" if twin else "production"}]
    if twin:
        env.append({"name": "VPC_SLOT", "value": "t00"})
        # the twin may be certified by staging brokers (production replicas
        # take only the public roots, vpc-term's default)
        env.append({"name": "VPC_CA_ROOTS", "value": "public,staging"})
    # requests let through to the engine at once: vLLM's --max-num-seqs (serve.sh)
    env.append({"name": "VPC_MAX_RUNNING", "value": "31"})
    for n, (_, _, root, off, _) in DISKS.items():
        env += [{"name": f"VPC_{n.upper()}_ROOTHASH", "value": root},
                {"name": f"VPC_{n.upper()}_HASHOFFSET", "value": str(off)}]
    env += [{"name": "VPC_POD_NAME", "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}}},
            {"name": "VPC_POD_IP", "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}}]
    pod = {"metadata": {"labels": {"app": name},
                        "annotations": {"io.katacontainers.config.hypervisor.default_memory": TD_BASE_MIB,
                                        "io.katacontainers.config.hypervisor.default_vcpus": "32",
                                        "io.katacontainers.config.hypervisor.kernel_params":
                                            "agent.guest_components_rest_api=attestation"}},
           "spec": {"runtimeClassName": "kata-qemu-nvidia-gpu-tdx",
                    "nodeSelector": {"intel.feature.node.kubernetes.io/tdx": "true",
                                     "katacontainers.io/kata-runtime": "true",
                                     "nvidia.com/cc.ready.state": "true"},
                    "terminationGracePeriodSeconds": 30,
                    "containers": [{"name": "replica", "image": image,
                                    "securityContext": {"privileged": True},
                                    "env": env,
                                    "ports": [{"name": "https", "containerPort": 8443}],
                                    "volumeDevices": [{"name": n, "devicePath": f"/dev/vpc-{n}"} for n in DISKS],
                                    "volumeMounts": [{"name": "valkey-auth", "mountPath": "/run/vpc/valkey",
                                                      "readOnly": True}],
                                    "readinessProbe": {"httpGet": {"scheme": "HTTPS", "path": "/healthz",
                                                                   "port": 8443},
                                                       "periodSeconds": 10, "failureThreshold": 3},
                                    "resources": {"limits": {"cpu": "32", "memory": TD_LIMIT, "nvidia.com/pgpu": "1"},
                                                  "requests": {"cpu": "4", "memory": TD_LIMIT,
                                                               "nvidia.com/pgpu": "1"}}}],
                    "volumes": [*({"name": n, "persistentVolumeClaim": {"claimName": d[4]}} for n, d in DISKS.items()),
                                {"name": "valkey-auth", "secret": {"secretName": "valkey-auth",
                                                                    "items": [{"key": "password", "path": "password"}]}}]}}
    return [{"apiVersion": "apps/v1", "kind": "StatefulSet", "metadata": {"name": name, "namespace": NS},
             "spec": {"serviceName": "vpc-slot", "replicas": 1 if twin else 2,
                      "podManagementPolicy": "Parallel",
                      "selector": {"matchLabels": {"app": name}}, "template": pod}}]

# Trustee v0.23.0 gRPC Attestation Service (the REST build has no NVIDIA
# verifier). Index digest; amd64 manifest sha256:5d48359c...
AS_IMAGE = ("ghcr.io/confidential-containers/staged-images/coco-as-grpc@"
            "sha256:3a656ce005fffbe702ab2d857845f46bacda4fa0024d3911dad93b66db864900")
AS_CONFIG = {
    "rvps_config": {"type": "BuiltIn"},
    "attestation_token_broker": {"duration_min": 5, "issuer_name": "vpc-as", "developer_name": "vgallant",
                                 "build_name": "trustee-v0.23.0",
                                 "profile_name": "tag:github.com,2024:confidential-containers/Trustee"},
    "storage_backend": {"storage_type": "LocalFs", "backends": {"local_fs": {
        "dir_path": "/opt/confidential-containers/attestation-service"}}},
    # Intel PCS directly (as G3), standard TCB updates (as go-tdx-guest);
    # NVIDIA through NRAS (the Local verifier is Hopper-only).
    "verifier_config": {
        "dcap_verifier": {"collateral_service": "https://api.trustedservices.intel.com/sgx/certification/v4/",
                          "tcb_update_type": "standard"},
        "nvidia_verifier": {"type": "Remote"}},
}

def attestation_service():
    lbl = {"app": "vpc-as"}
    return [
        {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "vpc-as-config", "namespace": NS},
         "data": {"config.json": json.dumps(AS_CONFIG, indent=1)}},
        {"apiVersion": "apps/v1", "kind": "Deployment", "metadata": {"name": "vpc-as", "namespace": NS},
         "spec": {"replicas": 1, "selector": {"matchLabels": lbl},
                  "template": {"metadata": {"labels": lbl}, "spec": {
                      "nodeSelector": {"kubernetes.io/hostname": NODE},
                      "enableServiceLinks": False,
                      "containers": [{"name": "as", "image": AS_IMAGE,
                                      "command": ["grpc-as", "--socket", "0.0.0.0:50004",
                                                  "--config-file", "/etc/vpc-as/config.json"],
                                      "ports": [{"containerPort": 50004}],
                                      "volumeMounts": [{"name": "config", "mountPath": "/etc/vpc-as"},
                                                       {"name": "work", "mountPath": "/opt/confidential-containers/attestation-service"}],
                                      "resources": {"requests": {"cpu": "100m", "memory": "128Mi"},
                                                    "limits": {"memory": "1Gi"}}}],
                      "volumes": [{"name": "config", "configMap": {"name": "vpc-as-config"}},
                                  {"name": "work", "emptyDir": {}}]}}}},
        {"apiVersion": "v1", "kind": "Service", "metadata": {"name": "vpc-as", "namespace": NS},
         "spec": {"selector": lbl, "ports": [{"name": "grpc", "port": 50004, "targetPort": 50004}]}},
    ]

def trustee(image, release):
    """Trustee in a CPU-only enclave (kata-qemu-tdx). Two
    containers: the upstream Attestation Service, unmodified and pinned by
    digest, listening on 127.0.0.1 only, its config a literal env value
    (genpolicy pins it, initdata measures it; a ConfigMap would be the
    host's); and the vpc-trustee front, which holds the enclave's TLS key,
    answers attest-v1 on :50006 and the gRPC API on :50005, and keeps each
    client's policies to its own connection."""
    cfg = json.dumps(AS_CONFIG, separators=(",", ":"), sort_keys=True)
    lbl = {"app": "vpc-trustee"}
    drop = {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}
    pod = {"metadata": {"labels": lbl,
                        "annotations": {"io.katacontainers.config.hypervisor.default_memory": "2048",
                                        "io.katacontainers.config.hypervisor.default_vcpus": "2",
                                        "io.katacontainers.config.hypervisor.kernel_params":
                                            "agent.guest_components_rest_api=attestation"}},
           "spec": {"runtimeClassName": "kata-qemu-tdx",
                    "nodeSelector": {"intel.feature.node.kubernetes.io/tdx": "true",
                                     "katacontainers.io/kata-runtime": "true"},
                    "terminationGracePeriodSeconds": 10,
                    "containers": [
                        {"name": "as", "image": AS_IMAGE,
                         "command": ["/bin/sh", "-c",
                                     'umask 077 && printf %s "$VPC_AS_CONFIG" > /run/vpc-as/config.json && '
                                     'exec grpc-as --socket 127.0.0.1:50004 --config-file /run/vpc-as/config.json '
                                     # ReadStream is denied, so nothing would drain this
                                     # output and the AS would block once ~94 KB waits
                                     # (internal/logsink); it was never readable anyway
                                     '>/dev/null 2>&1'],
                         "env": [{"name": "VPC_AS_CONFIG", "value": cfg}],
                         "securityContext": drop,
                         "volumeMounts": [{"name": "as-config", "mountPath": "/run/vpc-as"},
                                          {"name": "as-work",
                                           "mountPath": "/opt/confidential-containers/attestation-service"}],
                         "resources": {"requests": {"cpu": "250m", "memory": "512Mi"},
                                       "limits": {"cpu": "2", "memory": "1Gi"}}},
                        {"name": "front", "image": image,
                         "env": [{"name": "VPC_RELEASE", "value": release},
                                 {"name": "VPC_AS", "value": "127.0.0.1:50004"},
                                 {"name": "VPC_NAME", "value": "vpc-trustee.vpc.svc.cluster.local"}],
                         "securityContext": {"runAsUser": 65532, "runAsGroup": 65532,
                                             "readOnlyRootFilesystem": True, **drop},
                         "ports": [{"name": "grpc", "containerPort": 50005},
                                   {"name": "https", "containerPort": 50006}],
                         "readinessProbe": {"httpGet": {"scheme": "HTTPS", "path": "/healthz", "port": 50006},
                                            "periodSeconds": 10, "failureThreshold": 3},
                         "resources": {"requests": {"cpu": "100m", "memory": "128Mi"},
                                       "limits": {"cpu": "1", "memory": "256Mi"}}}],
                    # in enclave memory, not shared with the host
                    "volumes": [{"name": "as-config", "emptyDir": {"medium": "Memory", "sizeLimit": "1Mi"}},
                                {"name": "as-work", "emptyDir": {"medium": "Memory", "sizeLimit": "64Mi"}}]}}
    return [
        {"apiVersion": "v1", "kind": "Service", "metadata": {"name": "vpc-trustee", "namespace": NS},
         "spec": {"selector": lbl, "ports": [{"name": "grpc", "port": 50005, "targetPort": 50005},
                                             {"name": "https", "port": 50006, "targetPort": 50006}]}},
        {"apiVersion": "apps/v1", "kind": "StatefulSet", "metadata": {"name": "vpc-trustee", "namespace": NS},
         "spec": {"serviceName": "vpc-trustee", "replicas": 1, "selector": {"matchLabels": lbl},
                  "template": pod}}]

DOMAIN = "api.private.vgallant.ai"
LE_STAGING = "https://acme-staging-v02.api.letsencrypt.org/directory"
LE_PROD = "https://acme-v02.api.letsencrypt.org/directory"
# Google Trust Services, the CA the production brokers ask first
# (VPC_ACME_ORDER fallback-first); Let's Encrypt is the backup. Staging
# brokers keep Let's Encrypt first: they trust only its staging roots. Google is configured as the
# "fallback" account because it needs an EAB key: one per broker, each binds
# one account, from the optional Secret vpc-broker-eab (keys b0.json and
# b1.json; a secret, so not measured). Without a usable key the brokers use
# Let's Encrypt alone.
GOOGLE_TEST = "https://dv.acme-v02.test-api.pki.goog/directory"
GOOGLE_PROD = "https://dv.acme-v02.api.pki.goog/directory"

def revocations(path):
    """revoke.json: the certificates a broker release may revoke, a list of
    {"sha256": <certificate DER SHA-256>, "serial": <hex>} (cmd/vpc-broker/revoke.go)."""
    hexd = set("0123456789abcdef")
    rv = json.load(open(path))
    if not isinstance(rv, list) or not rv:
        sys.exit("revoke.json must be a non-empty list")
    for r in rv:
        if (not isinstance(r, dict) or set(r) != {"sha256", "serial"} or len(r["sha256"]) != 64
                or not set(r["sha256"]) <= hexd or not 0 < len(r["serial"]) <= 40 or not set(r["serial"]) <= hexd):
            sys.exit(f"revoke.json: want {{sha256, serial}} in lowercase hex, got {r!r}")
    if len({r["sha256"] for r in rv}) != len(rv):
        sys.exit("revoke.json: a certificate is listed twice")
    return sorted(rv, key=lambda r: r["sha256"])

def brokers(image, release, accept, trustee_accept, slot_names, prod, revoke=None):
    """Two CPU-only enclaves (kata-qemu-tdx). Everything they trust is a
    literal env value (pinned by genpolicy, measured by initdata): the
    accepted replica and Trustee measurements, the CA directory, the domain,
    the slots, and the certificates they may revoke (--revoke)."""
    acc = json.load(open(accept))
    if not isinstance(acc, list) or not acc:
        sys.exit("accept.json must be a non-empty list")
    tacc = json.load(open(trustee_accept))
    if not isinstance(tacc, list) or not tacc:
        sys.exit("trustee-accept.json must be a non-empty list")
    env = [{"name": "VPC_RELEASE", "value": release},
           {"name": "VPC_DOMAIN", "value": DOMAIN},
           {"name": "VPC_SLOTS", "value": slot_names},
           {"name": "VPC_ACCEPT", "value": json.dumps(acc, separators=(",", ":"), sort_keys=True)},
           {"name": "VPC_ACME_DIRECTORY", "value": LE_PROD if prod else LE_STAGING},
           {"name": "VPC_ACME_FALLBACK_DIRECTORY", "value": GOOGLE_PROD if prod else GOOGLE_TEST},
           {"name": "VPC_ACME_FALLBACK_EAB_DIR", "value": "/run/vpc/eab"},
           *([{"name": "VPC_ACME_ORDER", "value": "fallback-first"}] if prod else []),
           {"name": "VPC_ACME_EMAIL", "value": "security@vgallant.ai"},
           {"name": "VPC_VALKEY", "value": "valkey.vpc.svc.cluster.local:6379"},
           {"name": "VPC_VALKEY_PASSWORD_FILE", "value": "/run/vpc/valkey/password"},
           {"name": "VPC_TRUSTEE", "value": "vpc-trustee.vpc.svc.cluster.local:50005"},
           {"name": "VPC_TRUSTEE_HTTPS", "value": "vpc-trustee.vpc.svc.cluster.local:50006"},
           {"name": "VPC_TRUSTEE_ACCEPT", "value": json.dumps(tacc, separators=(",", ":"), sort_keys=True)}]
    if revoke:  # absent otherwise, so a release without one generates as before
        env.append({"name": "VPC_REVOKE", "value": json.dumps(revocations(revoke), separators=(",", ":"), sort_keys=True)})
    env += [{"name": "VPC_POD_NAME", "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}}},
            {"name": "VPC_POD_IP", "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}}]
    lbl = {"app": "vpc-broker"}
    pod = {"metadata": {"labels": lbl,
                        "annotations": {"io.katacontainers.config.hypervisor.default_memory": "2048",
                                        "io.katacontainers.config.hypervisor.default_vcpus": "2",
                                        "io.katacontainers.config.hypervisor.kernel_params":
                                            "agent.guest_components_rest_api=attestation"}},
           "spec": {"runtimeClassName": "kata-qemu-tdx",
                    "nodeSelector": {"intel.feature.node.kubernetes.io/tdx": "true",
                                     "katacontainers.io/kata-runtime": "true"},
                    "terminationGracePeriodSeconds": 10,
                    "containers": [{"name": "broker", "image": image, "env": env,
                                    "securityContext": {"runAsUser": 65532, "runAsGroup": 65532,
                                                        "allowPrivilegeEscalation": False,
                                                        "readOnlyRootFilesystem": True,
                                                        "capabilities": {"drop": ["ALL"]}},
                                    "ports": [{"name": "api", "containerPort": 8443},
                                              {"name": "alpn", "containerPort": 8444}],
                                    "volumeMounts": [{"name": "valkey-auth", "mountPath": "/run/vpc/valkey",
                                                      "readOnly": True},
                                                     {"name": "acme-eab", "mountPath": "/run/vpc/eab",
                                                      "readOnly": True}],
                                    "readinessProbe": {"httpGet": {"scheme": "HTTPS", "path": "/healthz",
                                                                   "port": 8443},
                                                       "periodSeconds": 10, "failureThreshold": 3},
                                    "resources": {"requests": {"cpu": "250m", "memory": "512Mi"},
                                                  "limits": {"cpu": "2", "memory": "512Mi"}}}],
                    "volumes": [{"name": "valkey-auth", "secret": {"secretName": "valkey-auth",
                                                                    "items": [{"key": "password", "path": "password"}]}},
                                {"name": "acme-eab", "secret": {"secretName": "vpc-broker-eab", "optional": True}}]}}
    return [
        {"apiVersion": "v1", "kind": "Service", "metadata": {"name": "vpc-broker", "namespace": NS},
         "spec": {"clusterIP": "None", "selector": lbl, "publishNotReadyAddresses": True,
                  "ports": [{"name": "api", "port": 8443, "targetPort": 8443},
                            {"name": "alpn", "port": 8444, "targetPort": 8444}]}},
        {"apiVersion": "apps/v1", "kind": "StatefulSet", "metadata": {"name": "vpc-broker", "namespace": NS},
         "spec": {"serviceName": "vpc-broker", "replicas": 2, "podManagementPolicy": "Parallel",
                  "selector": {"matchLabels": lbl}, "template": pod}}]

HAPROXY_IMAGE = ("haproxy:3.2.9-alpine@"
                 "sha256:ae91de18c97229ce0de925a69c6be2df58f4a11e0990052e94db0adbb941c607")
SVC = "vpc.svc.cluster.local"
HAPROXY_CFG = f"""# VGAIN Private Compute entry point. TCP only: it reads the TLS ClientHello's
# SNI and ALPN and passes the encrypted bytes on. It never terminates TLS,
# holds no key and keeps no traffic log.
global
    log stdout format raw local0 notice
    maxconn 20000

defaults
    mode tcp
    timeout connect 5s
    timeout client 15m
    timeout server 15m
    timeout check 5s

resolvers k8s
    parse-resolv-conf
    hold valid 10s
    hold nx 5s

frontend tls_in
    bind :443
    bind :30450
    tcp-request inspect-delay 5s
    tcp-request content accept if {{ req.ssl_hello_type 1 }}
    tcp-request content reject
    use_backend brokers_alpn if {{ req.ssl_alpn acme-tls/1 }}
    use_backend slot_r00 if {{ req.ssl_sni -i r00.{DOMAIN} }}
    use_backend slot_r01 if {{ req.ssl_sni -i r01.{DOMAIN} }}
    use_backend slots if {{ req.ssl_sni -i {DOMAIN} }}
    default_backend refuse

# TLS-ALPN-01 (RFC 8737): either broker answers; they share the challenge
# store and each answers only for its own and its attested peer's accounts.
backend brokers_alpn
    balance roundrobin
    default-server check resolvers k8s init-addr none inter 10s
    server b0 vpc-broker-0.vpc-broker.{SVC}:8444
    server b1 vpc-broker-1.vpc-broker.{SVC}:8444

# api.*: any slot whose engine is ready and which serves a CA-issued
# certificate (an uncertified slot would only fail clients' TLS checks); the
# enclave passes a request home. /healthz keys come sorted.
backend slots
    balance leastconn
    option httpchk
    http-check send meth GET uri /healthz ver HTTP/1.1 hdr Host {DOMAIN}
    http-check expect rstring '"ca_signed":true.*"engine_ready":true'
    default-server check check-ssl check-sni {DOMAIN} verify none resolvers k8s init-addr none inter 5s fall 2 rise 2
    server r00 vpc-slot-0.vpc-slot.{SVC}:8443
    server r01 vpc-slot-1.vpc-slot.{SVC}:8443

backend slot_r00
    server r00 vpc-slot-0.vpc-slot.{SVC}:8443 resolvers k8s init-addr none

backend slot_r01
    server r01 vpc-slot-1.vpc-slot.{SVC}:8443 resolvers k8s init-addr none

backend refuse
    tcp-request content reject
"""

def haproxy():
    lbl = {"app": "vpc-haproxy"}
    return [
        {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "vpc-haproxy", "namespace": NS},
         "data": {"haproxy.cfg": HAPROXY_CFG}},
        {"apiVersion": "apps/v1", "kind": "Deployment", "metadata": {"name": "vpc-haproxy", "namespace": NS},
         "spec": {"replicas": 1, "strategy": {"type": "Recreate"}, "selector": {"matchLabels": lbl},
                  "template": {"metadata": {"labels": lbl}, "spec": {
                      "nodeSelector": {"kubernetes.io/hostname": NODE},
                      "hostNetwork": True, "dnsPolicy": "ClusterFirstWithHostNet",
                      "enableServiceLinks": False, "automountServiceAccountToken": False,
                      "containers": [{"name": "haproxy", "image": HAPROXY_IMAGE,
                                      "command": ["haproxy", "-W", "-db", "-f", "/usr/local/etc/haproxy/haproxy.cfg"],
                                      # root only to bind :443; every capability but that one dropped
                                      "securityContext": {"runAsUser": 0, "allowPrivilegeEscalation": False,
                                                          "readOnlyRootFilesystem": True,
                                                          "capabilities": {"drop": ["ALL"],
                                                                           "add": ["NET_BIND_SERVICE"]}},
                                      "volumeMounts": [{"name": "cfg", "mountPath": "/usr/local/etc/haproxy"}],
                                      "resources": {"requests": {"cpu": "100m", "memory": "64Mi"},
                                                    "limits": {"memory": "512Mi"}}}],
                      "volumes": [{"name": "cfg", "configMap": {"name": "vpc-haproxy"}}]}}}}]

def write(path, docs):
    # JSON is valid YAML; one document per object
    with open(path, "w") as f:
        f.write("\n---\n".join(json.dumps(d, indent=1) for d in docs) + "\n")
    print(f"wrote {path}: {len(docs)} objects")

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] in (["base"], ["as"], ["haproxy"]) and not NODE:
        sys.exit("set VPC_NODE to the Kubernetes node name")
    if a[:1] == ["base"]:
        write(a[1], base())
    elif a[:1] == ["as"]:
        write(a[1], attestation_service())
    elif a[:1] == ["trustee"]:
        write(a[1], trustee(a[2], a[3]))
    elif a[:1] == ["broker"]:
        sl = a[a.index("--slots") + 1] if "--slots" in a else "r00,r01"
        rv = a[a.index("--revoke") + 1] if "--revoke" in a else None
        write(a[1], brokers(a[2], a[3], a[4], a[5], sl, "--prod" in a, rv))
    elif a[:1] == ["haproxy"]:
        write(a[1], haproxy())
    elif a[:1] == ["slots"]:
        write(a[1], slots(a[2], a[3], a[4], "--twin" in a))
    else:
        sys.exit(__doc__)
