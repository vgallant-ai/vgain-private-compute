// Package trustee asks the Confidential Containers Attestation Service
// (Trustee v0.23.0, gRPC build, verify only) for a second opinion on a
// replica's evidence before the broker lets a certificate be issued.
//
// Trustee is a second, independent implementation of the checks (Intel's
// DCAP library for TDX, the NRAS client for the GPU), not a root of trust: the
// broker's own checks (go-tdx-guest and package nras) run first, inside the
// broker enclave, and both must pass.
//
// Trustee runs in its own TDX enclave (cmd/vpc-trustee). The
// broker attests that enclave before every appraisal and talks to it only
// over TLS pinned to the key its quote binds (appraise.TrusteeEnclave), and
// the enclave keeps each connection's policies to that connection, so the
// host can neither answer in Trustee's place nor change the policy a broker's
// evidence is judged by. The answer is an EAR token (draft-ietf-rats-ear),
// signed with a key Trustee makes at start; the pinned, attested connection
// is what vouches for it, so the signature is read, not verified.
//
// aspb/ is generated from trustee v0.23.0 protos/attestation.proto
// (sha256 07171a21…77ec) by protoc 36.2, protoc-gen-go v1.36.12 and
// protoc-gen-go-grpc v1.6.2.
package trustee

import (
	"context"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee/aspb"
)

// Client talks to the Attestation Service.
type Client struct {
	AS       aspb.AttestationServiceClient
	PolicyID string // "vpc": the service uses vpc_cpu and vpc_gpu
}

// Accepted is one release's TD measurements (lowercase hex).
type Accepted struct {
	MRTD       string `json:"mr_td"`
	MRConfigID string `json:"mr_config_id"`
	RTMR0      string `json:"rtmr_0"`
	RTMR1      string `json:"rtmr_1"`
	RTMR2      string `json:"rtmr_2"`
}

// FromMeasurements turns quote measurements into an Accepted entry.
func FromMeasurements(m evidence.Measurements) Accepted {
	h := hex.EncodeToString
	return Accepted{MRTD: h(m.MRTD), MRConfigID: h(m.MRConfigID), RTMR0: h(m.RTMR[0]), RTMR1: h(m.RTMR[1]), RTMR2: h(m.RTMR[2])}
}

const regoHead = `package policy

import rego.v1

default executables := 33

default hardware := 97

default configuration := 36

default file_system := 0

default instance_identity := 0

default runtime_opaque := 0

default storage_opaque := 0

default sourced_data := 0

trust_claims := {
	"executables": executables,
	"hardware": hardware,
	"configuration": configuration,
	"file-system": file_system,
	"instance-identity": instance_identity,
	"runtime-opaque": runtime_opaque,
	"storage-opaque": storage_opaque,
	"sourced-data": sourced_data,
}
`

// MaxPolicyColumns is the longest line Trustee's Rego parser accepts
// ("line exceeds maximum column width of 1024").
const MaxPolicyColumns = 1024

// CPUPolicy is Trustee's default TDX policy with the reference values
// replaced by the accepted releases: genuine up-to-date TDX hardware, debug
// off, and MRTD, MRCONFIGID and RTMR0-2 equal to one accepted release.
func CPUPolicy(acc []Accepted) (string, error) {
	if len(acc) == 0 {
		return "", errors.New("trustee: no accepted release")
	}
	// One field per line. Trustee's Rego parser (regorus) refuses a line
	// longer than MaxPolicyColumns, and one accepted release written on a
	// single line already takes about 550 columns.
	b, err := json.MarshalIndent(acc, "", "\t")
	if err != nil {
		return "", err
	}
	return regoHead + `
accepted := ` + string(b) + `

hardware := 2 if {
	input.tdx
	input.tdx.quote.header.tee_type == "81000000"
	input.tdx.quote.header.vendor_id == "939a7233f79c4ca9940a0db3957f0607"
	input.tdx.tcb_status == "UpToDate"
	input.tdx.collateral_expiration_status == "0"
}

configuration := 2 if {
	input.tdx
	input.tdx.td_attributes.debug == false
}

executables := 3 if {
	input.tdx
	some a in accepted
	input.tdx.quote.body.mr_td == a.mr_td
	input.tdx.quote.body.mr_config_id == a.mr_config_id
	input.tdx.quote.body.rtmr_0 == a.rtmr_0
	input.tdx.quote.body.rtmr_1 == a.rtmr_1
	input.tdx.quote.body.rtmr_2 == a.rtmr_2
}
`, nil
}

// GPUPolicy is Trustee's default NVIDIA policy (ear_default_policy_gpu.rego)
// without reference driver/VBIOS lists: configuration is 3 when secure boot
// is on and debug is off.
const GPUPolicy = regoHead + `
hardware := 2 if {
	input.nvidia
	input.nvidia["x-nvidia-gpu-attestation-report-cert-chain"]["x-nvidia-cert-ocsp-status"] == "good"
	input.nvidia["x-nvidia-gpu-attestation-report-cert-chain"]["x-nvidia-cert-status"] == "valid"
	input.nvidia["x-nvidia-gpu-attestation-report-cert-chain-fwid-match"]
	input.nvidia["x-nvidia-gpu-attestation-report-parsed"]
	input.nvidia["x-nvidia-gpu-attestation-report-signature-verified"]
	input.nvidia["x-nvidia-gpu-arch-check"]
}

configuration := 3 if {
	input.nvidia.secboot
	input.nvidia.dbgstat == "disabled"
}

executables := 3 if {
	input.nvidia["x-nvidia-gpu-vbios-rim-cert-chain"]["x-nvidia-cert-ocsp-status"] == "good"
	input.nvidia["x-nvidia-gpu-vbios-rim-cert-chain"]["x-nvidia-cert-status"] == "valid"
	input.nvidia["x-nvidia-gpu-driver-rim-fetched"]
	input.nvidia["x-nvidia-gpu-driver-rim-measurements-available"]
	input.nvidia["x-nvidia-gpu-driver-rim-schema-validated"]
	input.nvidia["x-nvidia-gpu-driver-rim-signature-verified"]
	input.nvidia["x-nvidia-gpu-driver-rim-version-match"]
	input.nvidia["x-nvidia-gpu-vbios-rim-fetched"]
	input.nvidia["x-nvidia-gpu-vbios-rim-measurements-available"]
	input.nvidia["x-nvidia-gpu-vbios-rim-schema-validated"]
	input.nvidia["x-nvidia-gpu-vbios-rim-signature-verified"]
	input.nvidia["x-nvidia-gpu-vbios-rim-version-match"]
	input.nvidia.measres == "success"
}
`

func b64u(b []byte) string { return base64.RawURLEncoding.EncodeToString(b) }

// SetPolicies installs <id>_cpu for the accepted releases and <id>_gpu.
func (c *Client) SetPolicies(ctx context.Context, acc []Accepted) error {
	cpu, err := CPUPolicy(acc)
	if err != nil {
		return err
	}
	for id, p := range map[string]string{c.PolicyID + "_cpu": cpu, c.PolicyID + "_gpu": GPUPolicy} {
		if _, err := c.AS.SetAttestationPolicy(ctx, &aspb.SetPolicyRequest{PolicyId: id, Policy: b64u([]byte(p))}); err != nil {
			return fmt.Errorf("trustee: set policy %s: %w", id, err)
		}
	}
	return nil
}

// Input is one replica's evidence for one binding digest.
type Input struct {
	Quote      []byte // TDX quote
	CCEL       string // CC event log, standard base64 (optional)
	GPU        []byte // NRAS request body {"nonce","evidence_list","arch"} (optional)
	Digest     [32]byte
	MRConfigID []byte // expected init data digest
}

// Submod is one EAR submodule's appraisal. Trustee v0.23.0 writes the EAR
// claim names with underscores ("ear_status"), not the draft's dots.
type Submod struct {
	Status   string         `json:"ear_status"`
	Vector   map[string]int `json:"ear_trustworthiness_vector"`
	Policies []string       `json:"ear_appraisal_policy_ids"`
}

// Verdict is the service's answer.
type Verdict struct {
	Token   string            `json:"-"`
	Claims  json.RawMessage   `json:"-"`
	Submods map[string]Submod `json:"submods"`
}

// Evaluate sends the evidence. The TDX runtime data is the 64 ASCII hex
// characters of the digest (what REPORTDATA holds); the GPU runtime data is
// the digest itself (the NVIDIA nonce). Trustee compares both raw.
func (c *Client) Evaluate(ctx context.Context, in Input) (*Verdict, error) {
	tdx, err := json.Marshal(map[string]any{"quote": base64.StdEncoding.EncodeToString(in.Quote), "cc_eventlog": nilIfEmpty(in.CCEL)})
	if err != nil {
		return nil, err
	}
	reqs := []*aspb.IndividualAttestationRequest{{
		Tee:                      "tdx",
		Evidence:                 b64u(tdx),
		RuntimeData:              &aspb.IndividualAttestationRequest_RawRuntimeData{RawRuntimeData: b64u(evidence.ReportData(in.Digest))},
		InitData:                 &aspb.IndividualAttestationRequest_InitDataDigest{InitDataDigest: b64u(in.MRConfigID)},
		RuntimeDataHashAlgorithm: "sha384",
	}}
	if len(in.GPU) > 0 {
		var g struct {
			Arch string `json:"arch"`
			List []struct {
				Evidence    string `json:"evidence"`
				Certificate string `json:"certificate"`
			} `json:"evidence_list"`
		}
		if err := json.Unmarshal(in.GPU, &g); err != nil || len(g.List) == 0 {
			return nil, errors.New("trustee: GPU evidence is not an NRAS request body")
		}
		var devs []map[string]string
		for _, d := range g.List {
			devs = append(devs, map[string]string{"arch": strings.ToUpper(g.Arch), "evidence": d.Evidence, "certificate": d.Certificate})
		}
		nv, err := json.Marshal(map[string]any{"device_evidence_list": devs})
		if err != nil {
			return nil, err
		}
		reqs = append(reqs, &aspb.IndividualAttestationRequest{
			Tee:                      "nvidia",
			Evidence:                 b64u(nv),
			RuntimeData:              &aspb.IndividualAttestationRequest_RawRuntimeData{RawRuntimeData: b64u(in.Digest[:])},
			RuntimeDataHashAlgorithm: "sha384",
		})
	}
	resp, err := c.AS.AttestationEvaluate(ctx, &aspb.AttestationRequest{VerificationRequests: reqs, PolicyIds: []string{c.PolicyID}})
	if err != nil {
		return nil, fmt.Errorf("trustee: %w", err)
	}
	tok := resp.GetAttestationToken()
	parts := strings.Split(tok, ".")
	if len(parts) != 3 {
		return nil, errors.New("trustee: the answer is not a JWT")
	}
	pl, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return nil, fmt.Errorf("trustee: token payload: %w", err)
	}
	v := &Verdict{Token: tok, Claims: pl}
	if err := json.Unmarshal(pl, v); err != nil {
		return nil, fmt.Errorf("trustee: token claims: %w", err)
	}
	return v, nil
}

func nilIfEmpty(s string) any {
	if s == "" {
		return nil
	}
	return s
}

// Check requires an affirming CPU submodule with hardware 2, configuration 2
// and executables 3, and, when GPU evidence was sent, an affirming GPU
// submodule with hardware 2, configuration 3 and executables 3.
func (v *Verdict) Check(gpu bool) error {
	want := map[string]map[string]int{"cpu0": {"hardware": 2, "configuration": 2, "executables": 3}}
	if gpu {
		want["gpu0"] = map[string]int{"hardware": 2, "configuration": 3, "executables": 3}
	}
	for name, vec := range want {
		s, ok := v.Submods[name]
		if !ok {
			return fmt.Errorf("Trustee gave no %s appraisal", name)
		}
		if s.Status != "affirming" {
			return fmt.Errorf("Trustee %s: %s %v", name, s.Status, s.Vector)
		}
		for k, n := range vec {
			if s.Vector[k] != n {
				return fmt.Errorf("Trustee %s: %s is %d, want %d", name, k, s.Vector[k], n)
			}
		}
	}
	return nil
}
