# Security Advisories

This file covers what VGAIN Private Compute runs and where advisories for those parts come from. It says how they are watched and what to do when one is published, and records the current assessment of each one.

Last full review: **4 Dec 2026**.

## What the Enclaves Run

| Part | Version | Notes |
|---|---|---|
| Intel TDX platform | BIOS 0804 (30 Mar 2026), microcode 0x1000405 | Quote floor is TCB evaluation **21** (`tdxq.MinTCBEvaluation`, in the broker and in `vgain-attest`). |
| Kata Containers | 4.4.0 (commit `3fa2b14e`), QEMU hypervisor, guest kernel 6.18.62 | Agent policy from genpolicy: no exec, no log streaming, images pinned by digest. |
| CoCo guest components | commit `095f5c04` (the one Kata 4.4.0 pins) | Attestation Agent, image-rs. |
| CoCo Trustee | v0.23.0 Attestation Service, in its own TDX enclave | The `vpc-trustee` front accepts only `tdx` and `nvidia` evidence. |
| go-tdx-guest | v0.3.1 | The broker's own quote check and `vgain-attest`. |
| NVIDIA GPU | RTX PRO 6000 Blackwell, VBIOS 98.02.AF.00.01, guest driver **615.71.09** | The driver comes with Kata 4.4's GPU guest image. `nvidia-ml-py` 13.615.71. |
| vLLM | The vLLM project's nightly image at commit `5abeebdb5` (21 Dec 2026; CUDA 13.2, Python 3.14), by digest | On the software disk, unpatched, plus the two attention kernels in `image/kernels/` and the two plugins in `image/plugins/` (kernel routing; structured outputs), and nothing else (`image/record_check.py`, `image/layer_check.py`). Releases `vpc-2026.12.13-2` to `vpc-2026.12.19-1` ran commit `5a571ad7f7` with `image/vllm-hisparse-cc.patch`; releases up to `vpc-2026.12.07-1` ran commit `f247de72b` with `image/vllm-cc-fixes.patch` as well. |

## How They Are Watched

`vpc-watch` mails `security@` about:

- **Published GitHub security advisories** of `kata-containers/kata-containers`, `confidential-containers/trustee`, `confidential-containers/guest-components`, `google/go-tdx-guest`, `NVIDIA/nvtrust` and `vllm-project/vllm`. It reads them every 6 hours and sends one mail per new advisory.
- **A new Intel TCB evaluation** (Intel PCS `tcbevaluationdatanumbers`). It also keeps sending a standing alert while Intel's newest evaluation is above the quote floor.
- **The host PCCS:** its TDX TCB info, QE identity and CRLs within 7 days of their `nextUpdate`, or past it.

Three sources have no feed the monitor can read, so they are checked by hand. Check each one when a new TCB evaluation is published, and at least monthly:

- [Intel Security Center](https://www.intel.com/content/www/us/en/security-center/default.html): the INTEL-SA advisories behind each TCB recovery (TDX module, microcode, BIOS).
- [NVIDIA Product Security](https://www.nvidia.com/en-us/security/): GPU display driver, VBIOS and Confidential Computing bulletins.
- The ASUS ESC8000-E12 BIOS downloads, for the BIOS that carries a TCB recovery.

## What to Do With One

1. **Is our build affected?** For a build taken from a branch, compare commits, not version labels. Our vLLM is a main-branch build, so its label falls inside ranges like `< 0.34.0` even when the fix is already in it. To check:
   ```sh
   git clone --bare --filter=tree:0 https://github.com/vllm-project/vllm.git
   git -C vllm.git log --all --format=%H --grep='(#<fix PR>)'
   git -C vllm.git merge-base --is-ancestor <fix commit> 95be27ae6 && echo "fix is in our build"
   ```
   A fix can land under another PR number than the one the advisory names. If the named PR is not on main, search main's log for the fix by its title.
2. **Is the code reachable here?** Facts that usually decide it:
   - Of vLLM's API, the terminator `vpc-term` exposes only `GET /v1/models`, `GET /v1/models/{model}` and `POST /v1/chat/completions` (and their CORS preflights, answered by `vpc-term` itself), besides its own attestation and key routes. The request body passes an allowlist. `vpc-term` rebuilds `chat_template_kwargs` itself: the engine gets only one `reasoning_effort` level (`xhigh`, `high`, `low` or `off`) and, if the client set it, `preserve_thinking`.
   - vLLM listens on localhost inside the enclave.
   - Every image is pinned by digest, and we build each one.
   - The agent policy refuses exec and log streaming.
3. **What does it break?**
   - **Confidentiality or integrity.** This means one customer's prompt, output or key reaching another or the host, requests mixed across tenants, or a way past attestation or measurement. Fix it now: build a new release (new measurements, a new broker accept list) or raise a floor.
   - **Availability only.** Take the fix with the next planned upgrade. Performance and availability are outside this platform's confidentiality scope.
4. **Record it.** Add the assessment to the tables below and commit.

### A New Intel TCB Evaluation

1. Read its INTEL-SA advisories.
2. The owner installs the BIOS that carries it (TDX module and microcode). After any BIOS or TDX change, **cold power-cycle** the server; never warm-reboot it.
3. Check that a fresh quote's TCB status is `UpToDate` at the new evaluation, read against Intel PCS.
4. Raise `tdxq.MinTCBEvaluation` (broker and `vgain-attest`) and Trustee's `tcb_update_type`.
5. Build new broker and Trustee releases. The standing `tcb-floor` alert stops once the floor equals Intel's newest evaluation.

## Current Assessment (4 Dec 2026)

### Intel

| Item | State |
|---|---|
| TCB evaluation 22 (recovery 11 Aug 2026, IPU 2026.3) | **Not yet covered.** The platform is `OutOfDate` at evaluation 22 (INTEL-SA-01419, INTEL-SA-01436). It needs a BIOS that carries microcode 0x01000434 or later and a TDX module at SVN 9 or later. ASUS BIOS 0901 is not enough: its microcode is 0x01000423. Until a BIOS that meets both is published and installed, the floor stays at 21 and the `tcb-floor` alert stands. |
| TCB evaluation 21 (recovery 10 Feb 2026, IPU 2026.1) | Covered. The quote floor is 21. |
| Host PCCS data | Refreshed from Intel PCS on 4 Dec 2026; its TCB info and QE identity are next due on 3 Jan 2027. It had expired on 20–21 Nov. No checker reads it: all of them fetch from Intel PCS and reject expired data. The monitor alerts 7 days before it is due. |

### Kata Containers (all fixed in the running 4.4.0)

| Advisory | Severity | Fixed in | Here |
|---|---|---|---|
| GHSA-hjjf-cq78-fj3h (Firecracker read-only volumes writable) | medium | 4.4.0 | Fixed. We use QEMU, not Firecracker. |
| GHSA-958x-8rq9-832p (Dragonball virtio-pci OOB write) | medium | 4.4.0 | Fixed. Not Dragonball. |
| GHSA-37rf-pj8c-g5g3 (permissive annotation allowlist) | high | 4.3.0 | Fixed. |
| GHSA-ppr3-83x7-g97w (Dragonball virtio OOB) | medium | 4.3.0 | Fixed. Not Dragonball. |
| GHSA-fmg6-v47x-52wr (genpolicy allows chosen guest mounts) | high | 4.1.0 | Fixed. |
| GHSA-7fhf, GHSA-fgm4, GHSA-h8jv (mem-agent outside policy), GHSA-mp2j | high/critical | 4.0.0 | Fixed. |
| GHSA-2gv2, GHSA-rr59 | critical/medium | 3.31.0 | Fixed. |

### CoCo

| Advisory | Severity | Here |
|---|---|---|
| Trustee GHSA-648p-m5gr-58x4 (TPM PCR selection rebinding) | high | **Not affected.** It is in Trustee's TPM verifier. The `vpc-trustee` front refuses every TEE but `tdx` and `nvidia` (`cmd/vpc-trustee/main.go`), so TPM evidence never reaches the Attestation Service. Take v0.24.0 with the next Trustee release anyway. |
| Trustee GHSA-49mc-2q77-m99x, CVE-2025-61779 (KBS attestation-policy endpoint without authentication) | high | **Not affected.** Fixed in Trustee v0.15.0; we run v0.23.0. We also run only the Attestation Service, not the KBS. |
| Trustee GHSA-7jc6-j236-vvjw, CVE-2024-51997 (attestation token's `jwk` replaceable) | high | **Not affected.** Fixed in v0.8.2; we run v0.23.0. |
| guest-components GHSA-84rc-2q4r-45pc (image-rs hardlink path escape) | medium | **Fixed.** image-rs v0.20.0 is an ancestor of `095f5c04`, the commit Kata 4.4.0 ships. It also needs a hostile image layer, and our images are ours and pinned by digest. |

### Our Own Code (Review of 4 Dec 2026)

A security review of this repository found the issues below. All are fixed in replica release `vpc-2026.12.04-1` and the broker release built with it. Earlier replica releases are retired from the broker's accept list as the new ones roll out.

| Issue | Fix |
|---|---|
| A replica accepted any certificate chain for its own key, signed by any CA. | The chain must verify to a pinned public CA root (ISRG Root X1, X2, YE, YR; GTS Root R1–R4) for every name (`internal/tlsid`). |
| A replica forwarding to a peer checked the peer's measurements but not its TD attributes, so a debug-mode TD of the same release would pass. | Debug-mode peers are refused, TD attributes and XFAM must match, and the peer quote is appraised with the full Intel DCAP chain at the TCB floor (`internal/home`, `cmd/vpc-term`). |
| Callers without a key shared one attestation allowance, so junk requests could use it up for everyone. | Malformed requests are refused before they spend any allowance, and keyless callers are limited per source address. |
| A replica that restarted accepted a signed key list older than its start, up to the list's lifetime. | A list issued before the enclave started (2 minutes allowed for clock skew) is refused (`internal/keylist`). |
| Nothing in the measured image stopped a replica from serving with its GPU outside CC mode `on`. | The entry point refuses to start unless the GPU is in CC mode `on`. |

### go-tdx-guest and NVIDIA nvtrust

No published GitHub advisories.

### NVIDIA GPU Driver

| Advisory | Here |
|---|---|
| NvRoot CVE-2026-47591 and ForgePtr CVE-2026-47501 (local root from a process that can open the GPU; CVSS 7.8) | **Fixed in the enclaves.** The guest driver is 615.71.09, which public reports name as the R615 build that fixes both. Inside an enclave only vLLM opens the GPU. |
| The same, on the host | The host's own two GPUs run 595.112.07. The host is outside the trust boundary, so this does not touch the fleet's confidentiality. It is host hygiene: confirm the R595 fix for ForgePtr in NVIDIA's bulletin. |
| About 25 more NVIDIA Linux driver disclosures announced on 12 Nov | **Open.** Check NVIDIA's bulletins until they are out, then assess the guest driver. |

### vLLM (running main at `95be27ae6`, 18 Nov 2026)

**No published vLLM advisory affects the running code.** Each fix below was checked as an ancestor of `95be27ae6`. No security fix sits only on a v0.24–v0.33 release branch: every commit there without a match on main was checked, and none is a security fix.

| Advisory | What | Fix commit | Here |
|---|---|---|---|
| GHSA-55m4-88pw-2875 | DoS: speculative-token padding (`< 0.34.0`) | #63373 `aac1b2a4` | In the build. |
| GHSA-497v-rww5-557q | Thinking-budget quadratic scan (`< 0.34.0`) | #45984, #46425, #63373 | In the build. |
| GHSA-f2g9-pmwr-xwc7 | ReDoS in the error sanitiser (`< 0.34.0`) | #52120 `665bfc8a` | In the build. |
| GHSA-xgh8-qwjh-q853 | `/v1/systemone` skips the template-trust gate (`<= 0.34.0`) | #64503 `51be9ea6` | In the build. The route is also unreachable through `vpc-term`. |
| GHSA-v97p-wpxp-px84 | **Cross-user token leak**, async scheduling + PP (`< 0.21.0`) | #41133 `27702f6d` | In the build. |
| GHSA-7m6h-x95x-82q5 | **Cross-user data leak** (`< 0.21.0`) | in 0.27.0 | Long before our build. |
| GHSA-fpch-3xrf-7q96 | Thinking-budget state aliased onto another request (`< 0.28.0`) | #49613 `c94cdd0a` | In the build. |
| GHSA-rh6f-3x46-j33q | Prefix-cache extra keys collide across domains; EXIF ID aliasing (`< 0.31.0`) | #51899 `765872e7` | In the build. |
| GHSA-ph3r-5jfg-f84f | Multimodal cache desync, engine assert (availability) | `7268f6e3` (#57833) | In the build. |
| GHSA-935w-9g4m-p28p | Harmony tool continuations drop `cache_salt` (`/v1/responses`, GPT-OSS) | not on main by that PR | **Not reachable:** `vpc-term` exposes no `/v1/responses`, and the model is not GPT-OSS. |
| GHSA-6cxc-2vcg-w5qc | Stale `allowed_token_ids` mask on recycled rows | #43931, #48419 | In the build. |
| GHSA-542m, GHSA-gx7p | Template DoS, multimodal processor kwargs | #50300 `cff08b46`, #58830 `31f2e70c` | In the build. |
| GHSA-rhcx-5729-88vg | Cross-tenant DoS via prompt logprobs | patched in 0.31.0 | In the build (see the release-branch check above). |

Every other vLLM advisory published so far was patched in 0.33.0 or earlier, and main carried those fixes before 18 Nov.

When vLLM is next upgraded, pin a tagged release at least two weeks old. Run this review again for the new commit.
