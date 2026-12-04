#!/usr/bin/env python3
"""GPU evidence helper for the VGAIN Private Compute terminator.

Usage: gpu_evidence.py <nonce: 64 hex chars>
       gpu_evidence.py --check      (exit 0 only if the GPU is in CC mode `on`)
Prints the NVIDIA NRAS GPU attestation request body for the GPU(s) this enclave sees:
  {"nonce": <hex>, "evidence_list": [{"evidence": <b64>, "certificate": <b64>}], "arch": "BLACKWELL"}

Uses only NVIDIA's own NVML Confidential Computing calls (nvidia-ml-py, already in the vLLM
environment): nvmlDeviceGetConfComputeGpuAttestationReport and
nvmlDeviceGetConfComputeGpuCertificate, one call per run.

Before any evidence is made, the enclave checks its own GPU setup (one GPU
per trust domain, CC mode `on`, not `ppcie`), from NVML's system CC settings, the values
NVIDIA's own verifiers read: exactly one GPU, the CC feature enabled, developer tools off,
the production environment, no multi-GPU mode. Otherwise it gives no evidence, so the
broker certifies nothing.
"""
import base64
import ctypes
import json
import re
import sys

import pynvml

ARCH = "BLACKWELL"

WANT = {  # NVML system CC settings of a single GPU in CC mode `on`
    "ccFeature": pynvml.NVML_CC_SYSTEM_FEATURE_ENABLED,
    "devToolsMode": pynvml.NVML_CC_SYSTEM_DEVTOOLS_MODE_OFF,
    "environment": pynvml.NVML_CC_SYSTEM_ENVIRONMENT_PROD,
    "multiGpuMode": pynvml.NVML_CC_SYSTEM_MULTIGPU_NONE,
}


def cc_mode_problems():
    """What differs from one GPU in CC mode `on` (empty: nothing)."""
    s = pynvml.c_nvmlSystemConfComputeSettings_v1_t()
    ret = pynvml.nvmlSystemGetConfComputeSettings(ctypes.byref(s))
    if ret != pynvml.NVML_SUCCESS:
        return [f"NVML CC settings: {pynvml.NVMLError(ret)}"]
    bad = [f"{k}={getattr(s, k)} (want {v})" for k, v in WANT.items() if getattr(s, k) != v]
    n = pynvml.nvmlDeviceGetCount()
    if n != 1:
        bad.append(f"{n} GPUs in this enclave (want 1)")
    return bad


def check():
    """The entry point runs this before anything else: a replica whose GPU is
    not in CC mode `on` (off, devtools, ppcie) never starts, so every running
    replica of a release has its GPU in CC mode `on`, and a peer that proves
    it runs the same release proves that too."""
    pynvml.nvmlInit()
    try:
        bad = cc_mode_problems()
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    if bad:
        print("gpu_evidence.py: GPU not in CC mode on: " + "; ".join(bad), file=sys.stderr)
        return 1
    print("gpu_evidence.py: GPU in CC mode on")
    return 0


def main(argv):
    if argv[1:] == ["--check"]:
        return check()
    if len(argv) != 2 or not re.fullmatch(r"[0-9a-f]{64}", argv[1]):
        print("usage: gpu_evidence.py <64 lowercase hex chars>", file=sys.stderr)
        return 2
    nonce_hex = argv[1]
    nonce = bytes.fromhex(nonce_hex)
    pynvml.nvmlInit()
    try:
        bad = cc_mode_problems()
        if bad:
            print("gpu_evidence.py: GPU not in CC mode on: " + "; ".join(bad), file=sys.stderr)
            return 1
        out = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            rpt = pynvml.nvmlDeviceGetConfComputeGpuAttestationReport(h, nonce)
            cert = pynvml.nvmlDeviceGetConfComputeGpuCertificate(h)
            r = bytes(rpt.attestationReport[: int(rpt.attestationReportSize)])
            c = bytes(cert.attestationCertChain[: int(cert.attestationCertChainSize)])
            out.append({"evidence": base64.b64encode(r).decode(), "certificate": base64.b64encode(c).decode()})
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    json.dump({"nonce": nonce_hex, "evidence_list": out, "arch": ARCH}, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
